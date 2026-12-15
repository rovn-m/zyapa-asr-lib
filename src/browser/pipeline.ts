import type { AsrEngineConfig, DeviceDetector } from "../asr.js";
import { detectDevice } from "../asr.js";
import type { DiarizationEngineConfig } from "../diarization.js";
import { OperationAbortedError, PipelineStageError } from "../errors.js";
import { Pipeline, type ProcessRequestOptions } from "../pipeline.js";
import type { AsrResult, DiarSegment, PcmAudio, TranscriptionResult } from "../types.js";
import { decodeToMono16k, type DecodeAudioOptions } from "./decode.js";
import { BrowserDiarizationRuntime, type BrowserDiarizationRuntimeConfig } from "./runtime.js";

export type BrowserAudioInput = PcmAudio | Blob | ArrayBuffer;
export type BrowserDecoder = (
  input: Blob | ArrayBuffer,
  onProgress?: (fraction: number) => void,
  options?: DecodeAudioOptions,
) => Promise<PcmAudio>;

export interface BrowserPipelineConfig extends BrowserDiarizationRuntimeConfig {
  asr?: AsrEngineConfig;
  diarization?: DiarizationEngineConfig;
  detectDevice?: DeviceDetector;
}

function isPcmAudio(input: BrowserAudioInput): input is PcmAudio {
  return (
    typeof input === "object" &&
    input !== null &&
    "samples" in input &&
    input.samples instanceof Float32Array &&
    "sampleRate" in input &&
    typeof input.sampleRate === "number"
  );
}

/** Browser facade that adds Web Audio decoding to the portable Pipeline. */
export class BrowserPipeline {
  private decodeController: AbortController | null = null;
  private decodeOperation: Promise<void> | null = null;
  private disposed = false;
  private disposePromise: Promise<void> | null = null;

  constructor(
    private readonly pipeline: Pipeline,
    private readonly decoder: BrowserDecoder = decodeToMono16k,
  ) {}

  private async audio(input: BrowserAudioInput, options: ProcessRequestOptions): Promise<PcmAudio> {
    if (this.disposed) throw new Error("browser pipeline is disposed");
    if (isPcmAudio(input)) return input;
    if (this.decodeController) throw new Error("browser pipeline is already decoding audio");

    const controller = new AbortController();
    const forwardAbort = () => controller.abort(options.signal?.reason);
    options.signal?.addEventListener("abort", forwardAbort, { once: true });
    if (options.signal?.aborted) forwardAbort();
    this.decodeController = controller;
    const execution = Promise.resolve().then(() =>
      this.decoder(input, (progress) => options.onProgress?.({ type: "decode", progress }), {
        signal: controller.signal,
      }),
    );
    const tracked = execution.then(
      () => undefined,
      () => undefined,
    );
    this.decodeOperation = tracked;

    try {
      return await execution;
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") throw error;
      throw new PipelineStageError(
        "decode",
        error instanceof Error ? error.message : String(error),
        { cause: error },
      );
    } finally {
      options.signal?.removeEventListener("abort", forwardAbort);
      if (this.decodeOperation === tracked) {
        this.decodeOperation = null;
        this.decodeController = null;
      }
    }
  }

  async process(
    input: BrowserAudioInput,
    options: ProcessRequestOptions = {},
  ): Promise<TranscriptionResult> {
    return this.pipeline.process(await this.audio(input, options), options);
  }

  async transcribe(
    input: BrowserAudioInput,
    options: ProcessRequestOptions = {},
  ): Promise<AsrResult> {
    return this.pipeline.transcribe(await this.audio(input, options), options);
  }

  async diarize(
    input: BrowserAudioInput,
    options: ProcessRequestOptions = {},
  ): Promise<DiarSegment[]> {
    return this.pipeline.diarize(await this.audio(input, options), options);
  }

  async dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    this.disposed = true;
    this.decodeController?.abort(new OperationAbortedError("browser pipeline was disposed"));
    this.disposePromise = (async () => {
      await this.decodeOperation;
      await this.pipeline.dispose();
    })();
    return this.disposePromise;
  }
}

export function createBrowserPipeline(config: BrowserPipelineConfig): BrowserPipeline {
  const runtime = new BrowserDiarizationRuntime(config);
  const pipeline = new Pipeline({
    asr: config.asr,
    diarization: config.diarization,
    runtime,
    detectDevice: config.detectDevice ?? ((preference) => detectDevice(preference)),
  });
  return new BrowserPipeline(pipeline);
}
