import assert from "node:assert/strict";
import test from "node:test";

import {
  createNodePipeline,
  decodeWavPcm16,
  NodeDiarizationRuntime,
  type NodeOrtModule,
} from "../src/node/index.js";
import type { OrtTensor } from "../src/diarization.js";

function stereoWav(): Uint8Array {
  const buffer = new ArrayBuffer(44 + 8);
  const view = new DataView(buffer);
  const text = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index++) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + 8, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 2, true);
  view.setUint32(24, 16_000, true);
  view.setUint32(28, 64_000, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, 8, true);
  view.setInt16(44, 16_384, true);
  view.setInt16(46, -16_384, true);
  view.setInt16(48, 32_767, true);
  view.setInt16(50, 32_767, true);
  return new Uint8Array(buffer);
}

class FakeTensor implements OrtTensor {
  constructor(
    readonly type: string,
    readonly data: Float32Array | bigint[] | number[],
    readonly dims: readonly number[],
  ) {}
}

test("decodeWavPcm16 walks RIFF chunks and downmixes stereo", () => {
  const wave = decodeWavPcm16(stereoWav());
  assert.equal(wave.sampleRate, 16_000);
  assert.equal(wave.samples.length, 2);
  assert.equal(wave.samples[0], 0);
  assert.ok(Math.abs(wave.samples[1] - 0.999969482421875) < 1e-12);
});

test("NodeDiarizationRuntime lazily loads and releases an injected ORT session", async () => {
  let loads = 0;
  let releases = 0;
  const ort: NodeOrtModule = {
    Tensor: FakeTensor,
    InferenceSession: {
      create: async () => {
        loads++;
        return {
          run: async () => ({}),
          release: async () => {
            releases++;
          },
        };
      },
    },
  };
  const runtime = new NodeDiarizationRuntime({
    nemoModel: new Uint8Array([1, 2, 3]),
    ortLoader: async () => ort,
  });

  const deps = await runtime.getDeps({ device: "wasm" });
  assert.equal(deps.Tensor, FakeTensor);
  await assert.rejects(() => runtime.getDeps({ device: "webgpu" }), /WebGPU/);
  await runtime.dispose();
  assert.equal(loads, 1);
  assert.equal(releases, 1);
});

test("NodeDiarizationRuntime retries after initialization failure", async () => {
  let attempts = 0;
  const ort: NodeOrtModule = {
    Tensor: FakeTensor,
    InferenceSession: {
      create: async () => ({ run: async () => ({}) }),
    },
  };
  const runtime = new NodeDiarizationRuntime({
    nemoModelPath: "model.onnx",
    ortLoader: async () => ort,
    readFile: async () => {
      attempts++;
      if (attempts === 1) throw new Error("temporary read failure");
      return new Uint8Array([1, 2, 3]);
    },
  });

  await assert.rejects(() => runtime.getDeps({ device: "wasm" }), /temporary read failure/);
  await runtime.getDeps({ device: "wasm" });
  assert.equal(attempts, 2);
  await runtime.dispose();
});

test("createNodePipeline maps ASR backend selection to Transformers.js CPU", async () => {
  const devices: string[] = [];
  const pipeline = createNodePipeline({
    nemoModel: new Uint8Array([1]),
    asr: {
      pipelineFactory: async (_modelId, options) => {
        devices.push(options.device);
        return async (audio: Float32Array) => ({
          text: "node",
          chunks: [{ text: "node", timestamp: [0, audio.length / 16_000] }],
        });
      },
    },
  });

  const result = await pipeline.transcribe(
    { samples: new Float32Array(16_000), sampleRate: 16_000 },
    { language: "en" },
  );
  assert.equal(result.text, "node");
  assert.deepEqual(devices, ["cpu"]);
  await pipeline.dispose();
});

test("NodeDiarizationRuntime dispose releases a session created during disposal", async () => {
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
  const runtime = new NodeDiarizationRuntime({
    nemoModel: new Uint8Array([1]),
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

test("NodeDiarizationRuntime enforces model size and SHA-256 when configured", async () => {
  const ort: NodeOrtModule = {
    Tensor: FakeTensor,
    InferenceSession: { create: async () => ({ run: async () => ({}) }) },
  };
  const oversized = new NodeDiarizationRuntime({
    nemoModel: new Uint8Array([1, 2, 3, 4]),
    nemoModelMaxBytes: 3,
    ortLoader: async () => ort,
  });
  await assert.rejects(() => oversized.getDeps({ device: "wasm" }), /exceeds/);

  const mismatched = new NodeDiarizationRuntime({
    nemoModel: new Uint8Array([1, 2, 3]),
    nemoModelSha256: "0".repeat(64),
    ortLoader: async () => ort,
  });
  await assert.rejects(() => mismatched.getDeps({ device: "wasm" }), /SHA-256/);
});
