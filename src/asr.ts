import { pipeline } from "@huggingface/transformers";

import { AudioValidationError } from "./audio.js";
import { throwIfAborted } from "./errors.js";
import type { AsrModelSize, Backend, Device, ProcessOptions } from "./options.js";
import type { AsrChunk, AsrResult, PreparedAudio } from "./types.js";

export const MODEL_IDS: Readonly<Record<AsrModelSize, string>> = Object.freeze({
  tiny: "onnx-community/whisper-tiny",
  base: "onnx-community/whisper-base",
  small: "onnx-community/whisper-small",
  "large-v3-turbo": "onnx-community/whisper-large-v3-turbo",
});

export interface NavigatorLike {
  gpu?: { requestAdapter(): Promise<unknown> };
}

export interface ProgressInfo {
  status: string;
  file?: string;
  loaded?: number;
  total?: number;
  progress?: number;
}

export interface WhisperOutput {
  text: string;
  chunks?: { text: string; timestamp: [number, number | null] }[];
}

export type WhisperPipe = ((
  audio: Float32Array,
  options: Record<string, unknown>,
) => Promise<WhisperOutput>) & { dispose?: () => Promise<void> };

export interface AsrPipelineLoadOptions {
  device: Device;
  dtype: string;
  revision?: string;
  progress_callback?: (progress: ProgressInfo) => void;
  [key: string]: unknown;
}

export type AsrPipelineFactory = (
  modelId: string,
  options: AsrPipelineLoadOptions,
) => Promise<WhisperPipe>;

export type DeviceDetector = (preference: Backend) => Promise<Device>;

const defaultPipelineFactory: AsrPipelineFactory = async (modelId, options) => {
  const pipe = await pipeline(
    "automatic-speech-recognition",
    modelId,
    options as unknown as Parameters<typeof pipeline>[2],
  );
  return pipe as unknown as WhisperPipe;
};

/** Selects WebGPU when available, otherwise WASM, without assuming a browser global. */
export async function detectDevice(
  preference: Backend,
  nav: NavigatorLike | undefined = typeof navigator === "undefined"
    ? undefined
    : (navigator as NavigatorLike),
): Promise<Device> {
  if (preference === "wasm") return "wasm";
  if (preference === "webgpu") {
    if (!nav?.gpu) throw new Error("WebGPU is unavailable in this runtime");
    return "webgpu";
  }
  if (nav?.gpu) {
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) return "webgpu";
    } catch {
      // Fall through to WASM when adapter creation fails.
    }
  }
  return "wasm";
}

export function pickDtype(size: AsrModelSize, device: Device): string {
  if (device !== "webgpu") return "q8";
  if (size === "large-v3-turbo") return "fp16";
  return "fp32";
}

/** Collapses pathological runs of four or more repeated short Whisper tokens. */
export function deloop(text: string): string {
  return text
    .replace(/(?<![\p{L}\p{N}_])([\p{L}\p{N}_]{1,6})(?:[\s,]+\1(?![\p{L}\p{N}_])){3,}/giu, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
}

/** Runs Whisper with the same decoding policy as the original product pipeline. */
export function runWhisper(
  pipe: WhisperPipe,
  audio: Float32Array,
  language: string | null,
): Promise<WhisperOutput> {
  return pipe(audio, {
    language: language ?? undefined,
    task: "transcribe",
    return_timestamps: true,
    no_repeat_ngram_size: 3,
    compression_ratio_threshold: 2.4,
  });
}

export interface TranscribeChunkedOptions {
  signal?: AbortSignal;
}

/**
 * Transcribes 20-second trusted windows with up to five seconds of context on each
 * side. Chunks are accepted only when their center lies in the trusted interval.
 * Whisper output without timestamped chunks is intentionally not guessed into segments.
 */
export async function transcribeChunked(
  pipe: WhisperPipe,
  samples: Float32Array,
  sampleRate: number,
  language: string | null,
  onProgress?: (fraction: number, partial: AsrChunk[]) => void,
  options: TranscribeChunkedOptions = {},
): Promise<AsrChunk[]> {
  if (samples.length === 0) {
    throw new AudioValidationError("audio must contain at least one sample");
  }
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new AudioValidationError("sampleRate must be finite and greater than zero");
  }

  const trustedSeconds = 20;
  const contextSeconds = 5;
  const duration = samples.length / sampleRate;
  const windowCount = Math.max(1, Math.ceil(duration / trustedSeconds));
  const output: AsrChunk[] = [];

  for (let index = 0; index < windowCount; index++) {
    throwIfAborted(options.signal);
    const trustedStart = index * trustedSeconds;
    const trustedEnd = Math.min(duration, trustedStart + trustedSeconds);
    const sliceStart = Math.max(0, trustedStart - contextSeconds);
    const sliceEnd = Math.min(duration, trustedEnd + contextSeconds);
    const slice = samples.subarray(
      Math.round(sliceStart * sampleRate),
      Math.round(sliceEnd * sampleRate),
    );

    const result = await runWhisper(pipe, slice, language);
    throwIfAborted(options.signal);

    for (const chunk of result.chunks ?? []) {
      const start = (chunk.timestamp?.[0] ?? 0) + sliceStart;
      const end = (chunk.timestamp?.[1] ?? chunk.timestamp?.[0] ?? 0) + sliceStart;
      const middle = (start + Math.max(end, start)) / 2;
      if (middle < trustedStart || middle >= trustedEnd) continue;
      const text = deloop((chunk.text ?? "").trim());
      if (!text) continue;
      output.push({ start, end: Math.max(end, start), text });
    }

    onProgress?.(Math.min(1, trustedEnd / duration), output.slice());
  }

  return output;
}

export interface AsrEngineConfig {
  modelIds?: Partial<Record<AsrModelSize, string>>;
  revision?: string;
  /** Additional Transformers.js options, merged before the explicit device/dtype options. */
  pipelineOptions?: Record<string, unknown>;
  pipelineFactory?: AsrPipelineFactory;
  detectDevice?: DeviceDetector;
}

export interface AsrRunHooks {
  signal?: AbortSignal;
  /** Supplies a device already resolved by a high-level pipeline. */
  device?: Device;
  onModelProgress?: (progress: ProgressInfo) => void;
  onProgress?: (fraction: number) => void;
  onPartialResult?: (chunks: AsrChunk[]) => void;
}

/** Instance-scoped Whisper loader and transcription stage. */
export class AsrEngine {
  private readonly modelIds: Record<AsrModelSize, string>;
  private readonly pipelineFactory: AsrPipelineFactory;
  private readonly deviceDetector: DeviceDetector;
  private cached: { key: string; pipe: WhisperPipe } | null = null;
  private disposed = false;

  constructor(private readonly config: AsrEngineConfig = {}) {
    this.modelIds = { ...MODEL_IDS, ...config.modelIds };
    this.pipelineFactory = config.pipelineFactory ?? defaultPipelineFactory;
    this.deviceDetector = config.detectDevice ?? ((preference) => detectDevice(preference));
  }

  private assertUsable(): void {
    if (this.disposed) throw new Error("ASR engine is disposed");
  }

  async getPipeline(
    size: AsrModelSize,
    device: Device,
    onProgress?: (progress: ProgressInfo) => void,
    signal?: AbortSignal,
  ): Promise<WhisperPipe> {
    this.assertUsable();
    throwIfAborted(signal);
    const dtype = pickDtype(size, device);
    const modelId = this.modelIds[size];
    const key = `${modelId}|${this.config.revision ?? ""}|${device}|${dtype}`;
    if (this.cached?.key === key) return this.cached.pipe;

    if (this.cached) {
      await this.cached.pipe.dispose?.();
      this.cached = null;
    }

    const pipe = await this.pipelineFactory(modelId, {
      ...this.config.pipelineOptions,
      device,
      dtype,
      ...(this.config.revision ? { revision: this.config.revision } : {}),
      progress_callback: onProgress,
    });
    if (signal?.aborted) {
      await pipe.dispose?.();
      throwIfAborted(signal);
    }
    this.cached = { key, pipe };
    return pipe;
  }

  async transcribe(
    audio: PreparedAudio,
    options: Pick<ProcessOptions, "asrModel" | "language" | "backend">,
    hooks: AsrRunHooks = {},
  ): Promise<AsrResult> {
    this.assertUsable();
    throwIfAborted(hooks.signal);
    const device = hooks.device ?? (await this.deviceDetector(options.backend));
    const pipe = await this.getPipeline(
      options.asrModel,
      device,
      hooks.onModelProgress,
      hooks.signal,
    );
    const chunks = await transcribeChunked(
      pipe,
      audio.samples,
      audio.sampleRate,
      options.language,
      (fraction, partial) => {
        hooks.onProgress?.(fraction);
        hooks.onPartialResult?.(partial);
      },
      { signal: hooks.signal },
    );
    return {
      chunks,
      text: chunks.map((chunk) => chunk.text).join(" "),
      duration: audio.duration,
      language: options.language ?? undefined,
    };
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    const pipe = this.cached?.pipe;
    this.cached = null;
    await pipe?.dispose?.();
  }
}
