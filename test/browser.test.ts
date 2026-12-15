import assert from "node:assert/strict";
import test from "node:test";

import { Pipeline } from "../src/pipeline.js";
import {
  BrowserDiarizationRuntime,
  BrowserPipeline,
  decodeToMono16k,
  type BrowserOrtModule,
} from "../src/browser/index.js";
import type { DiarizationStage, AsrStage } from "../src/pipeline.js";
import type { OrtTensor } from "../src/diarization.js";

class FakeTensor implements OrtTensor {
  constructor(
    readonly type: string,
    readonly data: Float32Array | bigint[] | number[],
    readonly dims: readonly number[],
  ) {}
}

test("decodeToMono16k uses Web Audio and closes the decoding context", async () => {
  let closed = false;
  const rendered = {
    duration: 0.00025,
    getChannelData: () => new Float32Array([0, 0.5, -0.5, 1]),
  };
  const audioContextFactory = () =>
    ({
      decodeAudioData: async () => ({ duration: 0.00025 }),
      close: async () => {
        closed = true;
      },
    }) as unknown as AudioContext;
  const offlineAudioContextFactory = () =>
    ({
      createBufferSource: () => ({
        connect: () => {},
        start: () => {},
        buffer: null,
      }),
      destination: {},
      startRendering: async () => rendered,
    }) as unknown as OfflineAudioContext;

  const decoded = await decodeToMono16k(new ArrayBuffer(8), undefined, {
    audioContextFactory,
    offlineAudioContextFactory,
  });

  assert.equal(decoded.sampleRate, 16_000);
  assert.deepEqual(Array.from(decoded.samples), [0, 0.5, -0.5, 1]);
  assert.equal(closed, true);
});

test("BrowserDiarizationRuntime downloads once, reports progress and releases session", async () => {
  let fetches = 0;
  let releases = 0;
  const progress: number[] = [];
  const ort: BrowserOrtModule = {
    Tensor: FakeTensor,
    InferenceSession: {
      create: async () => ({
        run: async () => ({}),
        release: async () => {
          releases++;
        },
      }),
    },
  };
  const runtime = new BrowserDiarizationRuntime({
    nemoModelUrl: "https://example.test/nemo.onnx",
    fetcher: async () => {
      fetches++;
      return new Response(new Uint8Array([1, 2, 3]), {
        status: 200,
        headers: { "content-length": "3" },
      });
    },
    ortLoader: async () => ort,
  });

  const first = await runtime.getDeps({
    device: "wasm",
    onProgress: (event) => {
      if (event.progress != null) progress.push(event.progress);
    },
  });
  const second = await runtime.getDeps({ device: "wasm" });
  assert.equal(first.nemoSession, second.nemoSession);
  assert.equal(fetches, 1);
  assert.ok(progress.includes(1));
  await runtime.dispose();
  assert.equal(releases, 1);
});

test("BrowserPipeline accepts PCM without requiring browser globals", async () => {
  const asrStage: AsrStage = {
    transcribe: async () => ({
      chunks: [{ start: 0, end: 1, text: "browser" }],
      text: "browser",
      duration: 1,
    }),
    dispose: async () => {},
  };
  const diarizationStage: DiarizationStage = {
    diarize: async () => [{ start: 0, end: 1, speaker: "A" }],
    dispose: async () => {},
  };
  const pipeline = new BrowserPipeline(new Pipeline({ asrStage, diarizationStage }));

  const result = await pipeline.process({
    samples: new Float32Array(16_000).fill(0.1),
    sampleRate: 16_000,
  });
  assert.equal(result.utterances[0].text, "browser");
  await pipeline.dispose();
});

test("BrowserDiarizationRuntime retries a failed model download", async () => {
  let attempts = 0;
  const ort: BrowserOrtModule = {
    Tensor: FakeTensor,
    InferenceSession: {
      create: async () => ({ run: async () => ({}) }),
    },
  };
  const runtime = new BrowserDiarizationRuntime({
    nemoModelUrl: "https://example.test/nemo.onnx",
    fetcher: async () => {
      attempts++;
      if (attempts === 1) return new Response("failed", { status: 500 });
      return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
    },
    ortLoader: async () => ort,
  });

  await assert.rejects(() => runtime.getDeps({ device: "wasm" }), /HTTP 500/);
  await runtime.getDeps({ device: "wasm" });
  assert.equal(attempts, 2);
  await runtime.dispose();
});

test("BrowserDiarizationRuntime dispose releases a session created during disposal", async () => {
  let finishCreate!: () => void;
  let markCreateStarted!: () => void;
  const createStarted = new Promise<void>((resolve) => {
    markCreateStarted = resolve;
  });
  let releases = 0;
  const session = {
    run: async () => ({}),
    release: async () => {
      releases++;
    },
  };
  const runtime = new BrowserDiarizationRuntime({
    nemoModelUrl: new Uint8Array([1]),
    ortLoader: async () => ({
      Tensor: FakeTensor,
      InferenceSession: {
        create: () => {
          markCreateStarted();
          return new Promise((resolve) => {
            finishCreate = () => resolve(session);
          });
        },
      },
    }),
  });

  const loading = runtime.getDeps({ device: "wasm" });
  await createStarted;
  const disposing = runtime.dispose();
  finishCreate();
  await assert.rejects(() => loading, /disposed/);
  await disposing;
  assert.equal(releases, 1);
});

test("BrowserPipeline dispose tracks and aborts active encoded-audio decoding", async () => {
  let finishDecode!: () => void;
  let decodeAborted = false;
  const asrStage: AsrStage = {
    transcribe: async () => ({ chunks: [], text: "", duration: 1 }),
    dispose: async () => {},
  };
  const diarizationStage: DiarizationStage = {
    diarize: async () => [],
    dispose: async () => {},
  };
  const pipeline = new BrowserPipeline(
    new Pipeline({ asrStage, diarizationStage }),
    (_input, _progress, options) =>
      new Promise((resolve) => {
        options?.signal?.addEventListener("abort", () => {
          decodeAborted = true;
        });
        finishDecode = () => resolve({ samples: new Float32Array(16_000), sampleRate: 16_000 });
      }),
  );

  const processing = pipeline.process(new ArrayBuffer(8));
  await Promise.resolve();
  const disposing = pipeline.dispose();
  finishDecode();
  await assert.rejects(() => processing);
  await disposing;
  assert.equal(decodeAborted, true);
});

test("BrowserDiarizationRuntime enforces model size and SHA-256 when configured", async () => {
  const ort: BrowserOrtModule = {
    Tensor: FakeTensor,
    InferenceSession: { create: async () => ({ run: async () => ({}) }) },
  };
  const oversized = new BrowserDiarizationRuntime({
    nemoModelUrl: new Uint8Array([1, 2, 3, 4]),
    nemoModelMaxBytes: 3,
    ortLoader: async () => ort,
  });
  await assert.rejects(() => oversized.getDeps({ device: "wasm" }), /exceeds/);

  const mismatched = new BrowserDiarizationRuntime({
    nemoModelUrl: new Uint8Array([1, 2, 3]),
    nemoModelSha256: "0".repeat(64),
    ortLoader: async () => ort,
  });
  await assert.rejects(() => mismatched.getDeps({ device: "wasm" }), /SHA-256/);
});
