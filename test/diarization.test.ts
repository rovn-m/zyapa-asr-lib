import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  createSeededRandom,
  DiarizationEngine,
  estimateSpeakerCount,
  kmeansWeighted,
  melFeatures,
  resolveSegDtype,
  type DiarDeps,
  type OrtTensor,
  type SegmentationModel,
} from "../src/diarization.js";

test("resolveSegDtype preserves duration thresholds", () => {
  assert.equal(resolveSegDtype("auto", 120), "fp32");
  assert.equal(resolveSegDtype("auto", 120.1), "fp16");
  assert.equal(resolveSegDtype("auto", 1800), "fp16");
  assert.equal(resolveSegDtype("auto", 1800.1), "q8");
  assert.equal(resolveSegDtype("q8", 10), "q8");
});

test("seeded random and weighted spherical k-means are reproducible", () => {
  const first = createSeededRandom(42);
  const second = createSeededRandom(42);
  assert.deepEqual(
    Array.from({ length: 5 }, () => first()),
    Array.from({ length: 5 }, () => second()),
  );

  const embeddings = [
    Float32Array.from([1, 0]),
    Float32Array.from([0.99, 0.01]),
    Float32Array.from([0, 1]),
    Float32Array.from([0.01, 0.99]),
  ];
  const options = { random: createSeededRandom(7), restarts: 4 };
  const labelsA = kmeansWeighted(embeddings, [2, 2, 2, 2], 2, options);
  const labelsB = kmeansWeighted(embeddings, [2, 2, 2, 2], 2, {
    random: createSeededRandom(7),
    restarts: 4,
  });

  assert.deepEqual(labelsA, labelsB);
  assert.equal(labelsA[0], labelsA[1]);
  assert.equal(labelsA[2], labelsA[3]);
  assert.notEqual(labelsA[0], labelsA[2]);
});

test("average-linkage estimation separates two embedding groups", () => {
  const embeddings = [
    Float32Array.from([1, 0]),
    Float32Array.from([0.99, 0.01]),
    Float32Array.from([0, 1]),
    Float32Array.from([0.01, 0.99]),
  ];
  assert.equal(estimateSpeakerCount(embeddings, [2, 2, 2, 2], 0.3), 2);
  assert.equal(estimateSpeakerCount(embeddings, [2, 2, 2, 2], 0), 4);
});

test("melFeatures returns finite 80-bin features", async () => {
  const samples = new Float32Array(1600);
  for (let index = 0; index < samples.length; index++) {
    samples[index] = Math.sin(index / 10) * 0.1;
  }
  const features = await melFeatures(samples);

  assert.ok(features.T > 0);
  assert.equal(features.data.length, 80 * features.T);
  assert.ok(features.data.every(Number.isFinite));
});

test("melFeatures matches the original product golden vector", async () => {
  const samples = new Float32Array(1600);
  for (let index = 0; index < samples.length; index++) {
    samples[index] = ((index % 17) - 8) / 100 + Math.sin(index * 0.3) * 0.02;
  }
  const features = await melFeatures(samples);
  const expected = JSON.parse(
    readFileSync(new URL("./fixtures/mel-golden.json", import.meta.url), "utf8"),
  ) as { T: number; data: number[] };

  assert.equal(features.T, expected.T);
  assert.equal(features.data.length, expected.data.length);
  let maximumDifference = 0;
  for (let index = 0; index < expected.data.length; index++) {
    maximumDifference = Math.max(
      maximumDifference,
      Math.abs(features.data[index] - expected.data[index]),
    );
  }
  assert.ok(maximumDifference < 0.00002, `maximum difference ${maximumDifference}`);
});

function fakeSegmentationModel(segments: { start: number; end: number; id: number }[]) {
  const processor = async () => ({ input: true });
  Object.assign(processor, {
    post_process_speaker_diarization: () => segments,
  });
  const model: SegmentationModel = {
    processor: Object.assign(processor, {
      post_process_speaker_diarization: () => segments,
    }),
    model: async () => ({ logits: {} }),
  };
  return model;
}

class FakeTensor implements OrtTensor {
  constructor(
    readonly type: string,
    readonly data: Float32Array | BigInt64Array | Int32Array | Uint8Array | bigint[] | number[],
    readonly dims: readonly number[],
  ) {}
}

test("DiarizationEngine runs segment-embed-cluster with injected models", async () => {
  const samples = new Float32Array(4 * 16_000);
  samples.fill(0.1);
  let embeddingCall = 0;
  const deps: DiarDeps = {
    Tensor: FakeTensor,
    nemoSession: {
      run: async () => {
        const embedding = embeddingCall++ === 0 ? [1, 0] : [0, 1];
        return {
          embs: {
            data: Float32Array.from(embedding),
            dims: [1, 2],
          },
        };
      },
    },
  };
  const dtypes: unknown[] = [];
  const engine = new DiarizationEngine({
    segmentationLoader: async (_modelId, options) => {
      dtypes.push(options.dtype);
      return fakeSegmentationModel([
        { start: 0, end: 2, id: 0 },
        { start: 2, end: 4, id: 1 },
      ]);
    },
  });
  const phases: string[] = [];

  const segments = await engine.run(
    samples,
    deps,
    { numSpeakers: 2, clusterThreshold: 0.6, segQuality: "fp32", seed: 1 },
    { onProgress: (_fraction, phase) => phases.push(phase) },
  );
  await engine.dispose();

  assert.deepEqual(dtypes, ["fp32"]);
  assert.equal(segments.length, 2);
  assert.notEqual(segments[0].speaker, segments[1].speaker);
  assert.deepEqual(
    segments.map(({ start, end }) => ({ start, end })),
    [
      { start: 0, end: 2 },
      { start: 2, end: 4 },
    ],
  );
  assert.deepEqual(phases, ["seg-load", "seg-window", "embed", "embed", "cluster", "done"]);
});

test("DiarizationEngine honors cancellation before model loading", async () => {
  let loaded = false;
  const engine = new DiarizationEngine({
    segmentationLoader: async () => {
      loaded = true;
      return fakeSegmentationModel([]);
    },
  });
  const controller = new AbortController();
  controller.abort();

  await assert.rejects(
    () =>
      engine.run(
        new Float32Array(16_000).fill(0.1),
        { Tensor: FakeTensor, nemoSession: { run: async () => ({}) } },
        { numSpeakers: null, clusterThreshold: 0.6, segQuality: "auto", seed: null },
        { signal: controller.signal },
      ),
    { name: "AbortError" },
  );
  assert.equal(loaded, false);
});

test("DiarizationEngine rejects abort during the final segmentation call even with no segments", async () => {
  const controller = new AbortController();
  const processor = Object.assign(async () => ({}), {
    post_process_speaker_diarization: () => [],
  });
  const engine = new DiarizationEngine({
    segmentationLoader: async () => ({
      processor: processor as SegmentationModel["processor"],
      model: async () => {
        controller.abort();
        return { logits: {} };
      },
    }),
  });

  await assert.rejects(
    () =>
      engine.run(
        new Float32Array(16_000).fill(0.1),
        { Tensor: FakeTensor, nemoSession: { run: async () => ({}) } },
        { numSpeakers: null, clusterThreshold: 0.6, segQuality: "auto", seed: null },
        { signal: controller.signal },
      ),
    { name: "AbortError" },
  );
  await engine.dispose();
});

test("DiarizationEngine dispose waits for pending segmentation and releases it", async () => {
  let finishLoad!: (model: SegmentationModel) => void;
  let disposed = false;
  const model = fakeSegmentationModel([]);
  model.dispose = () => {
    disposed = true;
  };
  const engine = new DiarizationEngine({
    segmentationLoader: () =>
      new Promise((resolve) => {
        finishLoad = resolve;
      }),
  });
  const running = engine.run(
    new Float32Array(16_000).fill(0.1),
    { Tensor: FakeTensor, nemoSession: { run: async () => ({}) } },
    { numSpeakers: null, clusterThreshold: 0.6, segQuality: "fp32", seed: 1 },
  );

  const disposing = engine.dispose();
  finishLoad(model);
  await assert.rejects(() => running, /disposed/);
  await disposing;
  assert.equal(disposed, true);
});
