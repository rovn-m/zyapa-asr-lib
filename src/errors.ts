export class OperationAbortedError extends Error {
  override readonly name = "AbortError";

  constructor(message = "The operation was aborted", options?: { cause?: unknown }) {
    super(message, options);
  }
}

export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new OperationAbortedError(undefined, { cause: signal.reason });
  }
}

export type PipelineStage = "decode" | "asr" | "diarization" | "align";

export class PipelineStageError extends Error {
  override readonly name = "PipelineStageError";

  constructor(
    readonly stage: PipelineStage,
    message: string,
    options?: { cause?: unknown },
  ) {
    super(`${stage}: ${message}`, options);
  }
}
