export type AsrModelSize = "tiny" | "base" | "small" | "large-v3-turbo";
export type Backend = "auto" | "webgpu" | "wasm";
export type Device = Exclude<Backend, "auto">;
export type SegQuality = "auto" | "fp32" | "fp16" | "q8";

export interface ProcessOptions {
  /** Exact speaker count, or null to estimate it with agglomerative clustering. */
  numSpeakers: number | null;
  /** Whisper language code, or null for automatic detection. */
  language: string | null;
  asrModel: AsrModelSize;
  backend: Backend;
  /** Segmentation model precision; auto selects fp32/fp16/q8 by audio duration. */
  segQuality: SegQuality;
  /** Average cosine-distance threshold used to estimate speaker count. */
  clusterThreshold: number;
  /** Maximum input duration in seconds, or null for the complete recording. */
  limitSeconds: number | null;
  /** Maximum pause in seconds for merging adjacent utterances. */
  mergeGap: number;
  /** Optional 32-bit seed for reproducible k-means; null preserves Math.random behavior. */
  seed: number | null;
}

export const DEFAULT_PROCESS_OPTIONS: Readonly<ProcessOptions> = Object.freeze({
  numSpeakers: null,
  language: null,
  asrModel: "large-v3-turbo",
  backend: "auto",
  segQuality: "auto",
  clusterThreshold: 0.6,
  limitSeconds: null,
  mergeGap: 1,
  seed: null,
});

export class OptionsValidationError extends Error {
  override readonly name = "OptionsValidationError";

  constructor(message: string) {
    super(message);
  }
}

const ASR_MODELS: readonly AsrModelSize[] = ["tiny", "base", "small", "large-v3-turbo"];
const BACKENDS: readonly Backend[] = ["auto", "webgpu", "wasm"];
const SEG_QUALITIES: readonly SegQuality[] = ["auto", "fp32", "fp16", "q8"];

function includes<T extends string>(values: readonly T[], value: string): value is T {
  return values.includes(value as T);
}

/** Merges partial options with defaults and validates the resulting public contract. */
export function resolveProcessOptions(
  options: Partial<ProcessOptions> = {},
): ProcessOptions {
  const resolved: ProcessOptions = { ...DEFAULT_PROCESS_OPTIONS, ...options };

  if (resolved.numSpeakers !== null) {
    if (!Number.isInteger(resolved.numSpeakers) || resolved.numSpeakers < 1) {
      throw new OptionsValidationError("numSpeakers must be null or a positive integer");
    }
  }
  if (resolved.language !== null) {
    if (typeof resolved.language !== "string" || !resolved.language.trim()) {
      throw new OptionsValidationError("language must be null or a non-empty string");
    }
    resolved.language = resolved.language.trim();
  }
  if (!includes(ASR_MODELS, resolved.asrModel)) {
    throw new OptionsValidationError(`Unsupported ASR model: ${String(resolved.asrModel)}`);
  }
  if (!includes(BACKENDS, resolved.backend)) {
    throw new OptionsValidationError(`Unsupported backend: ${String(resolved.backend)}`);
  }
  if (!includes(SEG_QUALITIES, resolved.segQuality)) {
    throw new OptionsValidationError(`Unsupported segQuality: ${String(resolved.segQuality)}`);
  }
  if (
    !Number.isFinite(resolved.clusterThreshold) ||
    resolved.clusterThreshold < 0 ||
    resolved.clusterThreshold > 2
  ) {
    throw new OptionsValidationError("clusterThreshold must be between 0 and 2");
  }
  if (
    resolved.limitSeconds !== null &&
    (!Number.isFinite(resolved.limitSeconds) || resolved.limitSeconds <= 0)
  ) {
    throw new OptionsValidationError("limitSeconds must be null or greater than zero");
  }
  if (!Number.isFinite(resolved.mergeGap) || resolved.mergeGap < 0) {
    throw new OptionsValidationError("mergeGap must be finite and non-negative");
  }
  if (
    resolved.seed !== null &&
    (!Number.isInteger(resolved.seed) || resolved.seed < 0 || resolved.seed > 0xffff_ffff)
  ) {
    throw new OptionsValidationError("seed must be null or an unsigned 32-bit integer");
  }

  return resolved;
}
