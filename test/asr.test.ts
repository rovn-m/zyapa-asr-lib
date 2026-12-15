import assert from "node:assert/strict";
import test from "node:test";

import {
  AsrEngine,
  MODEL_REVISIONS,
  deloop,
  detectDevice,
  pickDtype,
  transcribeChunked,
  type WhisperOutput,
  type WhisperPipe,
} from "../src/asr.js";

test("pickDtype and deloop preserve the extracted ASR policies", () => {
  assert.equal(pickDtype("tiny", "wasm"), "q8");
  assert.equal(pickDtype("tiny", "cpu"), "q8");
  assert.equal(pickDtype("large-v3-turbo", "webgpu"), "fp16");
  assert.equal(pickDtype("small", "webgpu"), "fp32");
  assert.equal(deloop("  и, и и и   да  "), "и да");
});

test("detectDevice is safe without browser globals and honors explicit WASM", async () => {
  assert.equal(await detectDevice("auto", undefined), "wasm");
  assert.equal(await detectDevice("wasm", undefined), "wasm");
  await assert.rejects(() => detectDevice("webgpu", undefined), /WebGPU is unavailable/);

  const navigatorWithGpu = {
    gpu: { requestAdapter: async () => ({}) },
  };
  assert.equal(await detectDevice("auto", navigatorWithGpu), "webgpu");
});

test("transcribeChunked applies 20s trusted windows, 5s context and center deduplication", async () => {
  const samples = new Float32Array(45 * 10);
  const calls: number[][] = [];
  const responses: WhisperOutput[] = [
    {
      text: "start context-out",
      chunks: [
        { text: "start", timestamp: [0, 1] },
        { text: "context-out", timestamp: [21, 22] },
      ],
    },
    {
      text: "outside middle",
      chunks: [
        { text: "outside", timestamp: [1, 2] },
        { text: "middle", timestamp: [6, 7] },
      ],
    },
    {
      text: "end",
      chunks: [{ text: "end", timestamp: [6, 7] }],
    },
  ];
  const pipe = (async (audio: Float32Array) => {
    calls.push([audio[0], audio.length]);
    return responses[calls.length - 1];
  }) as WhisperPipe;
  const progress: number[] = [];

  const chunks = await transcribeChunked(pipe, samples, 10, "ru", (fraction) => {
    progress.push(fraction);
  });

  assert.deepEqual(
    calls.map(([, length]) => length),
    [25 * 10, 30 * 10, 10 * 10],
  );
  assert.deepEqual(
    chunks.map((chunk) => chunk.text),
    ["start", "middle", "end"],
  );
  assert.deepEqual(chunks[1], { start: 21, end: 22, text: "middle" });
  assert.deepEqual(progress, [20 / 45, 40 / 45, 1]);
});

test("transcribeChunked honors cancellation before inference", async () => {
  let called = false;
  const pipe = (async () => {
    called = true;
    return { text: "unexpected" };
  }) as WhisperPipe;
  const controller = new AbortController();
  controller.abort();

  await assert.rejects(
    () =>
      transcribeChunked(pipe, new Float32Array(160), 16_000, null, undefined, {
        signal: controller.signal,
      }),
    { name: "AbortError" },
  );
  assert.equal(called, false);
});

test("AsrEngine caches per instance and disposes a replaced model", async () => {
  const disposals: string[] = [];
  const loads: string[] = [];
  const factory = async (modelId: string, options: { device: string; dtype: string }) => {
    const key = `${modelId}|${options.device}|${options.dtype}`;
    loads.push(key);
    const pipe = (async () => ({ text: "", chunks: [] })) as WhisperPipe;
    pipe.dispose = async () => {
      disposals.push(key);
    };
    return pipe;
  };
  const engine = new AsrEngine({ pipelineFactory: factory });

  const first = await engine.getPipeline("tiny", "wasm");
  const same = await engine.getPipeline("tiny", "wasm");
  assert.equal(first, same);
  await engine.getPipeline("base", "wasm");
  await engine.dispose();

  assert.equal(loads.length, 2);
  assert.equal(disposals.length, 2);
  await assert.rejects(() => engine.getPipeline("tiny", "wasm"), /disposed/);
});

test("AsrEngine disposes a newly loaded model when cancellation races loading", async () => {
  const controller = new AbortController();
  let disposed = false;
  const engine = new AsrEngine({
    pipelineFactory: async () => {
      controller.abort();
      const pipe = (async () => ({ text: "", chunks: [] })) as WhisperPipe;
      pipe.dispose = async () => {
        disposed = true;
      };
      return pipe;
    },
  });

  await assert.rejects(() => engine.getPipeline("tiny", "wasm", undefined, controller.signal), {
    name: "AbortError",
  });
  assert.equal(disposed, true);
  await engine.dispose();
});

test("transcribeChunked uses slice end for an open-ended final chunk and skips unknown starts", async () => {
  const pipe = (async () => ({
    text: "final unknown",
    chunks: [
      { text: "final", timestamp: [2, null] },
      { text: "unknown", timestamp: [null, null] },
    ],
  })) as WhisperPipe;

  const chunks = await transcribeChunked(pipe, new Float32Array(100), 10, null);
  assert.deepEqual(chunks, [{ start: 2, end: 10, text: "final" }]);
});

test("AsrEngine dispose waits for pending load and releases the late pipeline", async () => {
  let finishLoad!: (pipe: WhisperPipe) => void;
  let disposed = false;
  const pipe = (async () => ({ text: "", chunks: [] })) as WhisperPipe;
  pipe.dispose = async () => {
    disposed = true;
  };
  const engine = new AsrEngine({
    pipelineFactory: () =>
      new Promise((resolve) => {
        finishLoad = resolve;
      }),
  });

  const loading = engine.getPipeline("tiny", "wasm");
  const disposing = engine.dispose();
  finishLoad(pipe);
  await assert.rejects(() => loading, /disposed/);
  await disposing;
  assert.equal(disposed, true);
});

test("AsrEngine pins default models but uses main for custom model IDs", async () => {
  const revisions: string[] = [];
  const engine = new AsrEngine({
    pipelineFactory: async (_modelId, options) => {
      revisions.push(options.revision as string);
      return async () => ({ text: "", chunks: [] });
    },
  });
  await engine.getPipeline("tiny", "wasm");
  await engine.dispose();

  const custom = new AsrEngine({
    modelIds: { tiny: "example/custom-whisper" },
    pipelineFactory: async (_modelId, options) => {
      revisions.push(options.revision as string);
      return async () => ({ text: "", chunks: [] });
    },
  });
  await custom.getPipeline("tiny", "wasm");
  await custom.dispose();

  assert.deepEqual(revisions, [MODEL_REVISIONS.tiny, "main"]);
});
