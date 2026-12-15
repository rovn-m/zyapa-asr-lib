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
