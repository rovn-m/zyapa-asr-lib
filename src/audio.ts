import type { PcmAudio, PreparedAudio } from "./types.js";

export const TARGET_SAMPLE_RATE = 16_000 as const;

export class AudioValidationError extends Error {
  override readonly name = "AudioValidationError";

  constructor(message: string) {
    super(message);
  }
}

export interface PrepareAudioOptions {
  /** Keep at most this many seconds. Must be finite and greater than zero. */
  limitSeconds?: number | null;
}

function validateLimit(limitSeconds: number | null | undefined): void {
  if (
    limitSeconds != null &&
    (!Number.isFinite(limitSeconds) || limitSeconds <= 0)
  ) {
    throw new AudioValidationError("limitSeconds must be finite and greater than zero");
  }
}

/**
 * Validates mono PCM, optionally truncates it, and linearly resamples it to 16 kHz.
 * The input array is never mutated. Already-compatible, untruncated input is reused.
 */
export function prepareAudio(
  input: PcmAudio,
  options: PrepareAudioOptions = {},
): PreparedAudio {
  if (!(input.samples instanceof Float32Array)) {
    throw new AudioValidationError("samples must be a Float32Array containing mono PCM");
  }
  if (!Number.isFinite(input.sampleRate) || input.sampleRate <= 0) {
    throw new AudioValidationError("sampleRate must be finite and greater than zero");
  }
  if (input.samples.length === 0) {
    throw new AudioValidationError("audio must contain at least one sample");
  }
  validateLimit(options.limitSeconds);

  for (const sample of input.samples) {
    if (!Number.isFinite(sample)) {
      throw new AudioValidationError("audio samples must contain only finite numbers");
    }
  }

  const limitSamples =
    options.limitSeconds == null
      ? input.samples.length
      : Math.min(
          input.samples.length,
          Math.floor(options.limitSeconds * input.sampleRate),
        );
  if (limitSamples === 0) {
    throw new AudioValidationError("limitSeconds removes the entire audio input");
  }

  const limited =
    limitSamples === input.samples.length
      ? input.samples
      : input.samples.slice(0, limitSamples);

  if (input.sampleRate === TARGET_SAMPLE_RATE) {
    return {
      samples: limited,
      sampleRate: TARGET_SAMPLE_RATE,
      duration: limited.length / TARGET_SAMPLE_RATE,
    };
  }

  const outputLength = Math.max(
    1,
    Math.round((limited.length * TARGET_SAMPLE_RATE) / input.sampleRate),
  );
  const samples = new Float32Array(outputLength);
  const ratio = input.sampleRate / TARGET_SAMPLE_RATE;

  for (let i = 0; i < outputLength; i++) {
    const position = i * ratio;
    const left = Math.min(Math.floor(position), limited.length - 1);
    const right = Math.min(left + 1, limited.length - 1);
    const fraction = position - Math.floor(position);
    samples[i] = limited[left] * (1 - fraction) + limited[right] * fraction;
  }

  return {
    samples,
    sampleRate: TARGET_SAMPLE_RATE,
    duration: samples.length / TARGET_SAMPLE_RATE,
  };
}
