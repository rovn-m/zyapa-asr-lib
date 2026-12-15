import { AutoModelForAudioFrameClassification, AutoProcessor } from "@huggingface/transformers";
import { computeMelSpectrogram } from "./audio-frontend.js";

import { AudioValidationError } from "./audio.js";
import type { ProgressInfo } from "./asr.js";
import { throwIfAborted } from "./errors.js";
import type { SegQuality } from "./options.js";
import type { DiarSegment } from "./types.js";

const SAMPLE_RATE = 16_000;
const WINDOW_SECONDS = 10;
const MIN_SEGMENT_SECONDS = 0.5;
const MERGE_GAP_SECONDS = 0.4;
const SILENCE_RMS_FLOOR = 0.002;

const N_MELS = 80;
const PREEMPHASIS = 0.97;
const LOG_GUARD = 2 ** -24;
const STD_EPSILON = 1e-5;
const AUTO_MAX_SPEAKERS = 8;
const AUTO_MIN_DURATION = 1.5;

export const DEFAULT_SEGMENTATION_MODEL = "onnx-community/pyannote-segmentation-3.0";
export const DEFAULT_SEGMENTATION_REVISION = "733a93b6473d019a773298e08cefa686894b1854";
export const SEG_AUTO_SHORT_SECONDS = 120;
export const SEG_AUTO_LONG_SECONDS = 1800;

export type DiarPhase = "seg-load" | "seg-window" | "embed" | "cluster" | "done";
export type DiarProgress = (
  fraction: number | null,
  phase: DiarPhase,
  index?: number,
  total?: number,
) => void;

export interface OrtTensor {
  data: Float32Array | BigInt64Array | Int32Array | Uint8Array | bigint[] | number[];
  readonly dims: readonly number[];
}

export type OrtTensorConstructor = new (
  type: string,
  data: Float32Array | bigint[] | number[],
  dims: number[],
) => OrtTensor;

export interface OrtSession {
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
}

export interface ReleasableOrtSession extends OrtSession {
  release?: () => void | Promise<void>;
}

/** Runtime-provided ONNX Tensor constructor and an initialized NeMo TitaNet session. */
export interface DiarDeps {
  Tensor: OrtTensorConstructor;
  nemoSession: OrtSession;
}

export interface SegmentationProcessor {
  (chunk: Float32Array): Promise<unknown>;
  post_process_speaker_diarization(logits: unknown, sampleCount: number): unknown;
}

export interface SegmentationModel {
  processor: SegmentationProcessor;
  model: (inputs: unknown) => Promise<{ logits: unknown }>;
  dispose?: () => void | Promise<void>;
}

export interface SegmentationLoadOptions {
  dtype: string;
  revision?: string;
  progress_callback?: (progress: ProgressInfo) => void;
  [key: string]: unknown;
}

export type SegmentationLoader = (
  modelId: string,
  options: SegmentationLoadOptions,
) => Promise<SegmentationModel>;

const defaultSegmentationLoader: SegmentationLoader = async (modelId, options) => {
  const model = await AutoModelForAudioFrameClassification.from_pretrained(
    modelId,
    options as unknown as Parameters<
      typeof AutoModelForAudioFrameClassification.from_pretrained
    >[1],
  );
  const processor = await AutoProcessor.from_pretrained(
    modelId,
    options as unknown as Parameters<typeof AutoProcessor.from_pretrained>[1],
  );
  const disposable = model as unknown as { dispose?: () => void | Promise<void> };
  return {
    model: model as unknown as SegmentationModel["model"],
    processor: processor as unknown as SegmentationProcessor,
    dispose: disposable.dispose?.bind(model),
  };
};

export function resolveSegDtype(quality: SegQuality, durationSeconds: number): string {
  if (quality !== "auto") return quality;
  if (durationSeconds <= SEG_AUTO_SHORT_SECONDS) return "fp32";
  if (durationSeconds <= SEG_AUTO_LONG_SECONDS) return "fp16";
  return "q8";
}

/** Mulberry32 PRNG used only when a reproducible clustering seed is requested. */
export function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

interface InternalSegment {
  start: number;
  end: number;
  id: string;
}

/** Computes NeMo-compatible normalized log-mel features for a mono 16 kHz slice. */
export async function melFeatures(slice: Float32Array): Promise<{ data: Float32Array; T: number }> {
  if (slice.length === 0) {
    throw new AudioValidationError("cannot extract embeddings from an empty segment");
  }
  const preemphasized = new Float32Array(slice.length);
  preemphasized[0] = slice[0];
  for (let index = 1; index < slice.length; index++) {
    preemphasized[index] = slice[index] - PREEMPHASIS * slice[index - 1];
  }
  const { data, T: frames } = computeMelSpectrogram(preemphasized);
  const melCount = N_MELS;

  for (let index = 0; index < data.length; index++) {
    data[index] = Math.log(data[index] + LOG_GUARD);
  }
  for (let mel = 0; mel < melCount; mel++) {
    const offset = mel * frames;
    let mean = 0;
    for (let frame = 0; frame < frames; frame++) mean += data[offset + frame];
    mean /= frames;
    let variance = 0;
    for (let frame = 0; frame < frames; frame++) {
      const difference = data[offset + frame] - mean;
      variance += difference * difference;
    }
    const std = Math.sqrt(variance / Math.max(1, frames - 1)) + STD_EPSILON;
    for (let frame = 0; frame < frames; frame++) {
      data[offset + frame] = (data[offset + frame] - mean) / std;
    }
  }
  return { data, T: frames };
}

function l2(values: Float32Array): Float32Array<ArrayBuffer> {
  let norm = 0;
  for (const value of values) norm += value * value;
  norm = Math.sqrt(norm) || 1;
  const normalized = new Float32Array(values.length);
  for (let index = 0; index < values.length; index++) {
    normalized[index] = values[index] / norm;
  }
  return normalized;
}

function cosine(left: Float32Array, right: Float32Array): number {
  let similarity = 0;
  for (let index = 0; index < left.length; index++) {
    similarity += left[index] * right[index];
  }
  return similarity;
}

export interface KMeansOptions {
  random?: () => number;
  restarts?: number;
  logger?: (message: string) => void;
}

/** Duration-weighted spherical k-means with best-of-N cosine inertia selection. */
export function kmeansWeighted(
  embeddings: Float32Array[],
  weights: number[],
  requestedK: number,
  options: KMeansOptions = {},
): number[] {
  const count = embeddings.length;
  if (count === 0) return [];
  if (weights.length !== count) throw new Error("weights must match embeddings");
  const k = Math.max(1, Math.min(requestedK, count));
  if (k <= 1 || count <= 1) return new Array(count).fill(0);

  const random = options.random ?? Math.random;
  const restarts = options.restarts ?? 20;
  const dimension = embeddings[0].length;
  const totalWeight = weights.reduce((sum, weight) => sum + weight, 0) || 1;
  let best = new Array<number>(count).fill(0);
  let bestInertia = -Infinity;
  const debugMinimumFractions: number[] = [];

  for (let restart = 0; restart < restarts; restart++) {
    const selected = new Set<number>();
    let attempts = 0;
    while (selected.size < k) {
      selected.add(Math.min(count - 1, Math.floor(random() * count)));
      if (++attempts > count * 100) {
        for (let index = 0; selected.size < k; index++) selected.add(index);
      }
    }
    let centroids = [...selected].map((index) => Float32Array.from(embeddings[index]));
    const labels = new Array<number>(count).fill(0);

    for (let iteration = 0; iteration < 50; iteration++) {
      let changed = false;
      for (let index = 0; index < count; index++) {
        let bestLabel = 0;
        let bestSimilarity = -Infinity;
        for (let cluster = 0; cluster < k; cluster++) {
          const similarity = cosine(embeddings[index], centroids[cluster]);
          if (similarity > bestSimilarity) {
            bestSimilarity = similarity;
            bestLabel = cluster;
          }
        }
        if (labels[index] !== bestLabel) {
          labels[index] = bestLabel;
          changed = true;
        }
      }

      centroids = Array.from({ length: k }, () => new Float32Array(dimension));
      const weightSums = new Array<number>(k).fill(0);
      for (let index = 0; index < count; index++) {
        const cluster = labels[index];
        weightSums[cluster] += weights[index];
        for (let component = 0; component < dimension; component++) {
          centroids[cluster][component] += embeddings[index][component] * weights[index];
        }
      }
      for (let cluster = 0; cluster < k; cluster++) {
        if (weightSums[cluster]) centroids[cluster] = l2(centroids[cluster]);
      }
      if (!changed) break;
    }

    let inertia = 0;
    for (let index = 0; index < count; index++) {
      inertia += weights[index] * cosine(embeddings[index], centroids[labels[index]]);
    }
    if (options.logger) {
      const clusterWeights = new Array<number>(k).fill(0);
      for (let index = 0; index < count; index++) {
        clusterWeights[labels[index]] += weights[index];
      }
      debugMinimumFractions.push(Math.min(...clusterWeights) / totalWeight);
    }
    if (inertia > bestInertia) {
      bestInertia = inertia;
      best = labels.slice();
    }
  }

  if (options.logger) {
    const clusterWeights = new Array<number>(k).fill(0);
    for (let index = 0; index < count; index++) {
      clusterWeights[best[index]] += weights[index];
    }
    options.logger(
      `k-means k=${k} n=${count} restarts=${restarts} inertia=${bestInertia.toFixed(3)} ` +
        `balance=${clusterWeights.map((weight) => (weight / totalWeight).toFixed(3)).join("/")} ` +
        `minFraction=${Math.min(...debugMinimumFractions).toFixed(3)}`,
    );
  }
  return best;
}

/** Average-linkage agglomerative estimate of speaker count, capped at eight. */
export function estimateSpeakerCount(
  embeddings: Float32Array[],
  durations: number[],
  threshold: number,
): number {
  const longIndices = embeddings
    .map((_, index) => index)
    .filter((index) => durations[index] >= AUTO_MIN_DURATION);
  const pool = longIndices.length >= 2 ? longIndices : embeddings.map((_, index) => index);
  if (pool.length <= 1) return 1;

  const clusters = pool.map((index) => [index]);
  const distance = (left: number[], right: number[]) => {
    let sum = 0;
    for (const a of left) {
      for (const b of right) sum += 1 - cosine(embeddings[a], embeddings[b]);
    }
    return sum / (left.length * right.length);
  };

  while (clusters.length > 1) {
    let bestLeft = 0;
    let bestRight = 1;
    let bestDistance = Infinity;
    for (let left = 0; left < clusters.length; left++) {
      for (let right = left + 1; right < clusters.length; right++) {
        const value = distance(clusters[left], clusters[right]);
        if (value < bestDistance) {
          bestDistance = value;
          bestLeft = left;
          bestRight = right;
        }
      }
    }
    if (bestDistance > threshold) break;
    clusters[bestLeft] = clusters[bestLeft].concat(clusters[bestRight]);
    clusters.splice(bestRight, 1);
  }
  return Math.max(1, Math.min(AUTO_MAX_SPEAKERS, clusters.length));
}

function segmentRms(samples: Float32Array, segment: InternalSegment): number {
  const start = Math.max(0, Math.round(segment.start * SAMPLE_RATE));
  const end = Math.min(samples.length, Math.round(segment.end * SAMPLE_RATE));
  if (end <= start) return 0;
  let sum = 0;
  for (let index = start; index < end; index++) sum += samples[index] * samples[index];
  return Math.sqrt(sum / (end - start));
}

function dropSilence(
  samples: Float32Array,
  segments: InternalSegment[],
): { kept: InternalSegment[]; dropped: number } {
  if (segments.length === 0) return { kept: segments, dropped: 0 };
  const kept = segments.filter((segment) => segmentRms(samples, segment) >= SILENCE_RMS_FLOOR);
  // Quiet recordings are kept intact when the gate would remove almost everything.
  if (kept.length < 2) return { kept: segments, dropped: 0 };
  return { kept, dropped: segments.length - kept.length };
}

async function embedSegment(deps: DiarDeps, slice: Float32Array): Promise<Float32Array> {
  const { data, T } = await melFeatures(slice);
  const output = await deps.nemoSession.run({
    audio_signal: new deps.Tensor("float32", data, [1, N_MELS, T]),
    length: new deps.Tensor("int64", [BigInt(T)], [1]),
  });
  if (!output.embs) throw new Error("NeMo session returned no 'embs' output");
  return l2(output.embs.data as Float32Array);
}

const yieldToEventLoop = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

export interface DiarizationRunOptions {
  numSpeakers: number | null;
  clusterThreshold: number;
  segQuality: SegQuality;
  seed: number | null;
}

export interface DiarizationRunHooks {
  signal?: AbortSignal;
  onProgress?: DiarProgress;
  onModelProgress?: (progress: ProgressInfo) => void;
}

export interface DiarizationEngineConfig {
  segmentationModelId?: string;
  revision?: string;
  segmentationOptions?: Record<string, unknown>;
  segmentationLoader?: SegmentationLoader;
  logger?: (message: string) => void;
}

/** Instance-scoped pyannote → NeMo → clustering diarization engine. */
export class DiarizationEngine {
  private readonly segmentationLoader: SegmentationLoader;
  private readonly segmentationModelId: string;
  private cached: { key: string; model: SegmentationModel } | null = null;
  private loading: { key: string; promise: Promise<SegmentationModel> } | null = null;
  private disposed = false;
  private disposePromise: Promise<void> | null = null;

  constructor(private readonly config: DiarizationEngineConfig = {}) {
    this.segmentationLoader = config.segmentationLoader ?? defaultSegmentationLoader;
    this.segmentationModelId = config.segmentationModelId ?? DEFAULT_SEGMENTATION_MODEL;
  }

  private assertUsable(): void {
    if (this.disposed) throw new Error("diarization engine is disposed");
  }

  private async loadSegmentation(
    dtype: string,
    onProgress?: (progress: ProgressInfo) => void,
    signal?: AbortSignal,
  ): Promise<SegmentationModel> {
    this.assertUsable();
    throwIfAborted(signal);
    const revision =
      this.config.revision ??
      (this.segmentationModelId === DEFAULT_SEGMENTATION_MODEL
        ? DEFAULT_SEGMENTATION_REVISION
        : "main");
    const key = `${this.segmentationModelId}|${revision}|${dtype}`;
    if (this.cached?.key === key) return this.cached.model;
    if (this.loading) {
      if (this.loading.key !== key) {
        throw new Error("another segmentation model load is already in progress");
      }
      const model = await this.loading.promise;
      throwIfAborted(signal);
      return model;
    }

    const pending = (async () => {
      if (this.cached) {
        const previous = this.cached;
        this.cached = null;
        await previous.model.dispose?.();
      }
      this.assertUsable();
      throwIfAborted(signal);
      const model = await this.segmentationLoader(this.segmentationModelId, {
        ...this.config.segmentationOptions,
        dtype,
        ...(revision ? { revision } : {}),
        progress_callback: onProgress,
      });
      if (this.disposed) {
        await model.dispose?.();
        throw new Error("diarization engine is disposed");
      }
      if (signal?.aborted) {
        await model.dispose?.();
        throwIfAborted(signal);
      }
      this.cached = { key, model };
      return model;
    })();
    this.loading = { key, promise: pending };
    try {
      return await pending;
    } finally {
      if (this.loading?.promise === pending) this.loading = null;
    }
  }

  private async segmentChunk(
    segmentation: SegmentationModel,
    chunk: Float32Array,
    offset: number,
  ): Promise<InternalSegment[]> {
    const inputs = await segmentation.processor(chunk);
    const { logits } = await segmentation.model(inputs);
    const raw = segmentation.processor.post_process_speaker_diarization(logits, chunk.length);
    const rawArray = raw as unknown[];
    const list = (Array.isArray(rawArray?.[0]) ? rawArray[0] : raw) as {
      start: number;
      end: number;
      id: number | string;
    }[];
    return list
      .map((segment) => ({
        start: Number(segment.start) + offset,
        end: Number(segment.end) + offset,
        id: `${offset}_${segment.id}`,
      }))
      .filter((segment) => segment.end > segment.start);
  }

  private async segment(
    segmentation: SegmentationModel,
    samples: Float32Array,
    hooks: DiarizationRunHooks,
  ): Promise<InternalSegment[]> {
    const step = Math.round(WINDOW_SECONDS * SAMPLE_RATE);
    const total = Math.max(1, Math.ceil(samples.length / step));
    const segments: InternalSegment[] = [];
    let completed = 0;

    for (let start = 0; start < samples.length; start += step) {
      throwIfAborted(hooks.signal);
      const chunk = samples.subarray(start, Math.min(samples.length, start + step));
      if (chunk.length < 0.3 * SAMPLE_RATE) break;
      segments.push(...(await this.segmentChunk(segmentation, chunk, start / SAMPLE_RATE)));
      throwIfAborted(hooks.signal);
      completed++;
      hooks.onProgress?.((completed / total) * 0.45, "seg-window", completed, total);
      await yieldToEventLoop();
    }

    segments.sort((left, right) => left.start - right.start);
    const merged: InternalSegment[] = [];
    for (const segment of segments) {
      const last = merged.at(-1);
      if (last && last.id === segment.id && segment.start - last.end < MERGE_GAP_SECONDS) {
        last.end = Math.max(last.end, segment.end);
      } else {
        merged.push({ ...segment });
      }
    }
    return merged.filter((segment) => segment.end - segment.start >= MIN_SEGMENT_SECONDS);
  }

  async run(
    samples: Float32Array,
    deps: DiarDeps,
    options: DiarizationRunOptions,
    hooks: DiarizationRunHooks = {},
  ): Promise<DiarSegment[]> {
    this.assertUsable();
    throwIfAborted(hooks.signal);
    if (samples.length === 0) {
      throw new AudioValidationError("audio must contain at least one sample");
    }

    hooks.onProgress?.(null, "seg-load");
    const dtype = resolveSegDtype(options.segQuality, samples.length / SAMPLE_RATE);
    const segmentation = await this.loadSegmentation(dtype, hooks.onModelProgress, hooks.signal);
    const allSegments = await this.segment(segmentation, samples, hooks);
    throwIfAborted(hooks.signal);
    if (allSegments.length === 0) {
      hooks.onProgress?.(1, "done");
      return [];
    }

    const { kept: segments, dropped } = dropSilence(samples, allSegments);
    if (dropped) this.config.logger?.(`silence gate dropped ${dropped} segments`);
    if (segments.length === 0) {
      hooks.onProgress?.(1, "done");
      return [];
    }

    const embeddings: Float32Array[] = [];
    for (let index = 0; index < segments.length; index++) {
      throwIfAborted(hooks.signal);
      const segment = segments[index];
      const slice = samples.subarray(
        Math.round(segment.start * SAMPLE_RATE),
        Math.min(samples.length, Math.round(segment.end * SAMPLE_RATE)),
      );
      embeddings.push(await embedSegment(deps, slice));
      hooks.onProgress?.(
        0.45 + ((index + 1) / segments.length) * 0.5,
        "embed",
        index + 1,
        segments.length,
      );
      if (index % 8 === 0) await yieldToEventLoop();
    }

    throwIfAborted(hooks.signal);
    hooks.onProgress?.(0.97, "cluster");
    const weights = segments.map((segment) => segment.end - segment.start);
    const estimated =
      options.numSpeakers ?? estimateSpeakerCount(embeddings, weights, options.clusterThreshold);
    const random = options.seed == null ? Math.random : createSeededRandom(options.seed);
    const labels = kmeansWeighted(embeddings, weights, estimated, {
      random,
      logger: this.config.logger,
    });

    const names = new Map<number, string>();
    for (const label of labels) {
      if (!names.has(label)) {
        names.set(label, `SPEAKER_${String(names.size).padStart(2, "0")}`);
      }
    }
    const output = segments.map((segment, index) => ({
      start: segment.start,
      end: segment.end,
      speaker: names.get(labels[index]) ?? "SPEAKER_00",
    }));
    output.sort((left, right) => left.start - right.start);
    hooks.onProgress?.(1, "done");
    return output;
  }

  async dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    this.disposed = true;
    this.disposePromise = (async () => {
      const pending = this.loading?.promise;
      if (pending) await pending.catch(() => undefined);
      const model = this.cached?.model;
      this.cached = null;
      await model?.dispose?.();
    })();
    return this.disposePromise;
  }
}

/**
 * One-shot low-level API. It creates and disposes a segmentation engine; reuse a
 * DiarizationEngine directly when processing multiple recordings.
 */
export async function runDiarization(
  samples: Float32Array,
  deps: DiarDeps,
  options: DiarizationRunOptions,
  hooks: DiarizationRunHooks = {},
  config: DiarizationEngineConfig = {},
): Promise<DiarSegment[]> {
  const engine = new DiarizationEngine(config);
  try {
    return await engine.run(samples, deps, options, hooks);
  } finally {
    await engine.dispose();
  }
}
