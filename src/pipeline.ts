import { buildResult } from "./alignment.js";
import {
  AsrEngine,
  detectDevice,
  type AsrRunHooks,
  type AsrEngineConfig,
  type DeviceDetector,
  type ProgressInfo,
} from "./asr.js";
import { prepareAudio } from "./audio.js";
import {
  DiarizationEngine,
  type DiarDeps,
  type DiarizationEngineConfig,
  type DiarizationRunHooks,
  type DiarizationRunOptions,
  type DiarPhase,
} from "./diarization.js";
import {
  OperationAbortedError,
  PipelineStageError,
  throwIfAborted,
  type PipelineStage,
} from "./errors.js";
import type { Device, ProcessOptions } from "./options.js";
import { resolveProcessOptions } from "./options.js";
import type {
  AsrChunk,
  AsrResult,
  DiarSegment,
  PcmAudio,
  PreparedAudio,
  TranscriptionResult,
} from "./types.js";

export interface ProcessHooks {
  signal?: AbortSignal;
  onProgress?: (event: PipelineProgressEvent) => void;
  onPartialResult?: (chunks: AsrChunk[]) => void;
}

export type ProcessRequestOptions = Partial<ProcessOptions> & ProcessHooks;

export type PipelineProgressEvent =
  | { type: "decode"; progress: number }
  | {
      type: "model";
      model: string;
      progress: number | null;
      file?: string;
      loaded?: number;
      total?: number;
      status?: string;
    }
  | { type: "asr"; progress: number }
  | {
      type: "diarization";
      progress: number | null;
      phase: DiarPhase;
      index?: number;
      total?: number;
    }
  | { type: "align"; progress: 1 };

export interface AsrStage {
  transcribe(
    audio: PreparedAudio,
    options: Pick<ProcessOptions, "asrModel" | "language" | "backend">,
    hooks: AsrRunHooks,
  ): Promise<AsrResult>;
  dispose(): Promise<void>;
}

export interface DiarizationStageHooks extends DiarizationRunHooks {
  device?: Device;
  onDownload?: (progress: ProgressInfo) => void;
}

export interface DiarizationStage {
  diarize(
    audio: PreparedAudio,
    options: DiarizationRunOptions & Pick<ProcessOptions, "backend">,
    hooks: DiarizationStageHooks,
  ): Promise<DiarSegment[]>;
  dispose(): Promise<void>;
}

export interface DiarizationRuntimeContext {
  device: Device;
  signal?: AbortSignal;
  onProgress?: (progress: ProgressInfo) => void;
}

export interface DiarizationRuntime {
  getDeps(context: DiarizationRuntimeContext): Promise<DiarDeps>;
  dispose?(): void | Promise<void>;
}

export interface DiarizationModelRunner {
  run(
    samples: Float32Array,
    deps: DiarDeps,
    options: DiarizationRunOptions,
    hooks?: DiarizationRunHooks,
  ): Promise<DiarSegment[]>;
  dispose(): Promise<void>;
}

export interface PipelineConfig {
  asr?: AsrEngineConfig;
  diarization?: DiarizationEngineConfig;
  runtime?: DiarizationRuntime;
  detectDevice?: DeviceDetector;
  /** Custom stages are useful for specialized runtimes and deterministic contract tests. */
  asrStage?: AsrStage;
  diarizationStage?: DiarizationStage;
  diarizationEngine?: DiarizationModelRunner;
}

class RuntimeDiarizationStage implements DiarizationStage {
  constructor(
    private readonly engine: DiarizationModelRunner,
    private readonly runtime: DiarizationRuntime,
    private readonly deviceDetector: DeviceDetector,
  ) {}

  async diarize(
    audio: PreparedAudio,
    options: DiarizationRunOptions & Pick<ProcessOptions, "backend">,
    hooks: DiarizationStageHooks,
  ): Promise<DiarSegment[]> {
    const device = hooks.device ?? (await this.deviceDetector(options.backend));
    const deps = await this.runtime.getDeps({
      device,
      signal: hooks.signal,
      onProgress: hooks.onDownload,
    });
    return this.engine.run(audio.samples, deps, options, hooks);
  }

  async dispose(): Promise<void> {
    const results = await Promise.allSettled([
      this.engine.dispose(),
      Promise.resolve(this.runtime.dispose?.()),
    ]);
    const errors = results
      .filter((result): result is PromiseRejectedResult => result.status === "rejected")
      .map((result) => result.reason);
    if (errors.length) throw new AggregateError(errors, "failed to dispose diarization resources");
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function modelFraction(progress: ProgressInfo): number | null {
  if (typeof progress.progress === "number" && Number.isFinite(progress.progress)) {
    return Math.max(
      0,
      Math.min(1, progress.progress > 1 ? progress.progress / 100 : progress.progress),
    );
  }
  if (
    typeof progress.loaded === "number" &&
    typeof progress.total === "number" &&
    progress.total > 0
  ) {
    return Math.max(0, Math.min(1, progress.loaded / progress.total));
  }
  return null;
}

function modelEvent(model: string, progress: ProgressInfo): PipelineProgressEvent {
  return {
    type: "model",
    model,
    progress: modelFraction(progress),
    ...(progress.file ? { file: progress.file } : {}),
    ...(progress.loaded != null ? { loaded: progress.loaded } : {}),
    ...(progress.total != null ? { total: progress.total } : {}),
    ...(progress.status ? { status: progress.status } : {}),
  };
}

function splitOptions(options: ProcessRequestOptions): {
  resolved: ProcessOptions;
  hooks: ProcessHooks;
} {
  const { signal, onProgress, onPartialResult, ...values } = options;
  return {
    resolved: resolveProcessOptions(values),
    hooks: { signal, onProgress, onPartialResult },
  };
}

/** High-level ASR + diarization orchestration with explicit lifecycle and cancellation. */
export class Pipeline {
  private readonly asr: AsrStage;
  private readonly diarization: DiarizationStage;
  private activeController: AbortController | null = null;
  private activeOperation: Promise<void> | null = null;
  private disposed = false;

  constructor(config: PipelineConfig) {
    const deviceDetector = config.detectDevice ?? ((preference) => detectDevice(preference));
    this.asr =
      config.asrStage ??
      new AsrEngine({
        ...config.asr,
        detectDevice: config.asr?.detectDevice ?? deviceDetector,
      });

    if (config.diarizationStage) {
      this.diarization = config.diarizationStage;
    } else {
      if (!config.runtime) {
        throw new Error("runtime is required when no custom diarizationStage is supplied");
      }
      this.diarization = new RuntimeDiarizationStage(
        config.diarizationEngine ?? new DiarizationEngine(config.diarization),
        config.runtime,
        deviceDetector,
      );
    }
  }

  private async runExclusive<T>(
    externalSignal: AbortSignal | undefined,
    task: (signal: AbortSignal, controller: AbortController) => Promise<T>,
  ): Promise<T> {
    if (this.disposed) throw new Error("pipeline is disposed");
    if (this.activeController) throw new Error("pipeline is already running an operation");

    const controller = new AbortController();
    const forwardAbort = () => controller.abort(externalSignal?.reason);
    externalSignal?.addEventListener("abort", forwardAbort, { once: true });
    if (externalSignal?.aborted) forwardAbort();
    this.activeController = controller;

    const execution = task(controller.signal, controller);
    const tracked = execution.then(
      () => undefined,
      () => undefined,
    );
    this.activeOperation = tracked;

    try {
      return await execution;
    } finally {
      externalSignal?.removeEventListener("abort", forwardAbort);
      if (this.activeOperation === tracked) {
        this.activeOperation = null;
        this.activeController = null;
      }
    }
  }

  private static stageError(stage: PipelineStage, error: unknown): Error {
    if (error instanceof OperationAbortedError || error instanceof PipelineStageError) {
      return error;
    }
    return new PipelineStageError(stage, errorMessage(error), { cause: error });
  }

  async transcribe(input: PcmAudio, options: ProcessRequestOptions = {}): Promise<AsrResult> {
    const { resolved, hooks } = splitOptions(options);
    return this.runExclusive(hooks.signal, async (signal) => {
      throwIfAborted(signal);
      const audio = prepareAudio(input, { limitSeconds: resolved.limitSeconds });
      try {
        return await this.asr.transcribe(audio, resolved, {
          signal,
          onModelProgress: (progress) =>
            hooks.onProgress?.(modelEvent(resolved.asrModel, progress)),
          onProgress: (progress) => hooks.onProgress?.({ type: "asr", progress }),
          onPartialResult: hooks.onPartialResult,
        });
      } catch (error) {
        throw Pipeline.stageError("asr", error);
      }
    });
  }

  async diarize(input: PcmAudio, options: ProcessRequestOptions = {}): Promise<DiarSegment[]> {
    const { resolved, hooks } = splitOptions(options);
    return this.runExclusive(hooks.signal, async (signal) => {
      throwIfAborted(signal);
      const audio = prepareAudio(input, { limitSeconds: resolved.limitSeconds });
      try {
        return await this.diarization.diarize(audio, resolved, {
          signal,
          onModelProgress: (progress) => hooks.onProgress?.(modelEvent("segmentation", progress)),
          onDownload: (progress) => hooks.onProgress?.(modelEvent("nemo", progress)),
          onProgress: (progress, phase, index, total) =>
            hooks.onProgress?.({
              type: "diarization",
              progress,
              phase,
              ...(index != null ? { index } : {}),
              ...(total != null ? { total } : {}),
            }),
        });
      } catch (error) {
        throw Pipeline.stageError("diarization", error);
      }
    });
  }

  async process(
    input: PcmAudio,
    options: ProcessRequestOptions = {},
  ): Promise<TranscriptionResult> {
    const { resolved, hooks } = splitOptions(options);
    return this.runExclusive(hooks.signal, async (signal, controller) => {
      throwIfAborted(signal);
      const audio = prepareAudio(input, { limitSeconds: resolved.limitSeconds });

      const asrPromise = (async () => {
        try {
          return await this.asr.transcribe(audio, resolved, {
            signal,
            onModelProgress: (progress) =>
              hooks.onProgress?.(modelEvent(resolved.asrModel, progress)),
            onProgress: (progress) => hooks.onProgress?.({ type: "asr", progress }),
            onPartialResult: hooks.onPartialResult,
          });
        } catch (error) {
          throw Pipeline.stageError("asr", error);
        }
      })();

      const diarizationPromise = (async () => {
        try {
          return await this.diarization.diarize(audio, resolved, {
            signal,
            onModelProgress: (progress) => hooks.onProgress?.(modelEvent("segmentation", progress)),
            onDownload: (progress) => hooks.onProgress?.(modelEvent("nemo", progress)),
            onProgress: (progress, phase, index, total) =>
              hooks.onProgress?.({
                type: "diarization",
                progress,
                phase,
                ...(index != null ? { index } : {}),
                ...(total != null ? { total } : {}),
              }),
          });
        } catch (error) {
          throw Pipeline.stageError("diarization", error);
        }
      })();

      let asrResult: AsrResult;
      let diarization: DiarSegment[];
      try {
        [asrResult, diarization] = await Promise.all([asrPromise, diarizationPromise]);
      } catch (error) {
        controller.abort(error);
        await Promise.allSettled([asrPromise, diarizationPromise]);
        throw error;
      }

      throwIfAborted(signal);
      try {
        const result = buildResult(
          asrResult.chunks,
          diarization,
          audio.duration,
          resolved.mergeGap,
        );
        hooks.onProgress?.({ type: "align", progress: 1 });
        return result;
      } catch (error) {
        throw Pipeline.stageError("align", error);
      }
    });
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    this.activeController?.abort(new OperationAbortedError("pipeline was disposed"));
    const active = this.activeOperation;
    if (active) await active;

    const results = await Promise.allSettled([this.asr.dispose(), this.diarization.dispose()]);
    const errors = results
      .filter((result): result is PromiseRejectedResult => result.status === "rejected")
      .map((result) => result.reason);
    if (errors.length) throw new AggregateError(errors, "failed to dispose pipeline resources");
  }
}

export { PipelineStageError } from "./errors.js";
