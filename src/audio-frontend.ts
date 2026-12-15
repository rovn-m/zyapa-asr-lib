const FFT_SIZE = 512;
const FRAME_LENGTH = 400;
const HOP_LENGTH = 160;
const MEL_COUNT = 80;
const SAMPLE_RATE = 16_000;
const FREQUENCY_BINS = FFT_SIZE / 2 + 1;
const CENTER_PADDING = Math.floor((FFT_SIZE - 1) / 2) + 1;

function hannWindow(): Float64Array {
  const window = new Float64Array(FRAME_LENGTH);
  const factor = (2 * Math.PI) / (FRAME_LENGTH - 1);
  for (let index = 0; index < FRAME_LENGTH; index++) {
    window[index] = 0.5 - 0.5 * Math.cos(index * factor);
  }
  return window;
}

function hzToMel(frequency: number): number {
  return frequency >= 1000
    ? 15 + Math.log(frequency / 1000) * (27 / Math.log(6.4))
    : (3 * frequency) / 200;
}

function melToHz(mel: number): number {
  return mel >= 15 ? 1000 * Math.exp((Math.log(6.4) / 27) * (mel - 15)) : (200 * mel) / 3;
}

function slaneyMelFilters(): Float32Array[] {
  const melMin = hzToMel(0);
  const melMax = hzToMel(SAMPLE_RATE / 2);
  const centerFrequencies = Float64Array.from({ length: MEL_COUNT + 2 }, (_, index) =>
    melToHz(melMin + (index * (melMax - melMin)) / (MEL_COUNT + 1)),
  );
  const fftFrequencies = Float64Array.from(
    { length: FREQUENCY_BINS },
    (_, index) => (index * (SAMPLE_RATE / 2)) / (FREQUENCY_BINS - 1),
  );

  return Array.from({ length: MEL_COUNT }, (_, mel) => {
    const lower = centerFrequencies[mel];
    const center = centerFrequencies[mel + 1];
    const upper = centerFrequencies[mel + 2];
    const normalization = 2 / (upper - lower);
    const filter = new Float32Array(FREQUENCY_BINS);
    for (let bin = 0; bin < FREQUENCY_BINS; bin++) {
      const down = (fftFrequencies[bin] - lower) / (center - lower);
      const up = (upper - fftFrequencies[bin]) / (upper - center);
      filter[bin] = Math.max(0, Math.min(down, up)) * normalization;
    }
    return filter;
  });
}

function reflectOffset(index: number, width: number): number {
  return Math.abs(((index + width) % (2 * width)) - width);
}

function reflectPad(samples: Float32Array): Float32Array {
  const width = samples.length - 1;
  const padded = new Float32Array(samples.length + 2 * CENTER_PADDING);
  padded.set(samples, CENTER_PADDING);
  for (let index = 1; index <= CENTER_PADDING; index++) {
    padded[CENTER_PADDING - index] = samples[reflectOffset(index, width)];
    padded[width + CENTER_PADDING + index] = samples[reflectOffset(width - index, width)];
  }
  return padded;
}

function fftInPlace(real: Float64Array, imaginary: Float64Array): void {
  const size = real.length;
  for (let index = 1, reversed = 0; index < size; index++) {
    let bit = size >> 1;
    for (; reversed & bit; bit >>= 1) reversed ^= bit;
    reversed ^= bit;
    if (index < reversed) {
      [real[index], real[reversed]] = [real[reversed], real[index]];
      [imaginary[index], imaginary[reversed]] = [imaginary[reversed], imaginary[index]];
    }
  }

  for (let block = 2; block <= size; block <<= 1) {
    const angle = (-2 * Math.PI) / block;
    const stepReal = Math.cos(angle);
    const stepImaginary = Math.sin(angle);
    for (let start = 0; start < size; start += block) {
      let twiddleReal = 1;
      let twiddleImaginary = 0;
      for (let offset = 0; offset < block / 2; offset++) {
        const even = start + offset;
        const odd = even + block / 2;
        const oddReal = real[odd] * twiddleReal - imaginary[odd] * twiddleImaginary;
        const oddImaginary = real[odd] * twiddleImaginary + imaginary[odd] * twiddleReal;
        real[odd] = real[even] - oddReal;
        imaginary[odd] = imaginary[even] - oddImaginary;
        real[even] += oddReal;
        imaginary[even] += oddImaginary;
        const nextReal = twiddleReal * stepReal - twiddleImaginary * stepImaginary;
        twiddleImaginary = twiddleReal * stepImaginary + twiddleImaginary * stepReal;
        twiddleReal = nextReal;
      }
    }
  }
}

let cachedWindow: Float64Array | null = null;
let cachedFilters: Float32Array[] | null = null;

/** Fixed NeMo-compatible STFT + Slaney mel frontend with no runtime-specific dependencies. */
export function computeMelSpectrogram(samples: Float32Array): {
  data: Float32Array;
  T: number;
} {
  cachedWindow ??= hannWindow();
  cachedFilters ??= slaneyMelFilters();
  const padded = reflectPad(samples);
  const frames = 1 + Math.floor((padded.length - FRAME_LENGTH) / HOP_LENGTH);
  const magnitudes = new Float32Array(FREQUENCY_BINS * frames);

  for (let frame = 0; frame < frames; frame++) {
    const real = new Float64Array(FFT_SIZE);
    const imaginary = new Float64Array(FFT_SIZE);
    const offset = frame * HOP_LENGTH;
    for (let index = 0; index < FRAME_LENGTH; index++) {
      real[index] = padded[offset + index] * cachedWindow[index];
    }
    fftInPlace(real, imaginary);
    for (let bin = 0; bin < FREQUENCY_BINS; bin++) {
      magnitudes[bin * frames + frame] = real[bin] ** 2 + imaginary[bin] ** 2;
    }
  }

  const output = new Float32Array(MEL_COUNT * frames);
  for (let mel = 0; mel < MEL_COUNT; mel++) {
    const filter = cachedFilters[mel];
    for (let frame = 0; frame < frames; frame++) {
      let sum = 0;
      for (let bin = 0; bin < FREQUENCY_BINS; bin++) {
        sum += filter[bin] * magnitudes[bin * frames + frame];
      }
      output[mel * frames + frame] = Math.max(1e-10, sum);
    }
  }
  return { data: output, T: frames };
}
