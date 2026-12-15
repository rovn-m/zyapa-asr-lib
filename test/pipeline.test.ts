import assert from "node:assert/strict";
import test from "node:test";

import {
  Pipeline,
  PipelineStageError,
  type AsrStage,
  type DiarizationStage,
} from "../src/pipeline.js";
import type { AsrResult, PreparedAudio } from "../src/types.js";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const audio: PreparedAudio = {
  samples: new Float32Array(16_000).fill(0.1),
  sampleRate: 16_000,
  duration: 1,
};

function fakeAsr(result?: AsrResult): AsrStage {
  return {
    transcribe: async () =>
      result ?? {
        chunks: [{ start: 0, end: 1, text: "hello" }],
        text: "hello",
        duration: 1,
        language: "en",
      },
    dispose: async () => {},
  };
}

const fakeDiarization: DiarizationStage = {
  diarize: async () => [{ start: 0, end: 1, speaker: "raw-speaker" }],
  dispose: async () => {},
};

test("Pipeline.process starts both stages, aligns output and emits progress", async () => {
  const asrDeferred = deferred<AsrResult>();
  const diarDeferred = deferred<{ start: number; end: number; speaker: string }[]>();
  const started: string[] = [];
  const asr: AsrStage = {
    transcribe: (prepared, _options, hooks) => {
      started.push("asr");
      assert.equal(prepared.sampleRate, 16_000);
      hooks.onProgress?.(0.5);
      hooks.onPartialResult?.([{ start: 0, end: 1, text: "partial" }]);
      return asrDeferred.promise;
    },
    dispose: async () => {},
  };
  const diarization: DiarizationStage = {
    diarize: (_audio, _options, hooks) => {
      started.push("diarization");
      hooks.onProgress?.(1, "done");
      return diarDeferred.promise;
    },
    dispose: async () => {},
  };
  const pipeline = new Pipeline({ asrStage: asr, diarizationStage: diarization });
  const events: string[] = [];
  const partial: string[] = [];

  const processing = pipeline.process(
    { samples: new Float32Array(8000).fill(0.1), sampleRate: 8000 },
    {
      language: "en",
      onProgress: (event) => events.push(event.type),
      onPartialResult: (chunks) => partial.push(chunks[0].text),
    },
  );
  await Promise.resolve();
  assert.deepEqual(started, ["asr", "diarization"]);

  asrDeferred.resolve({
    chunks: [{ start: 0, end: 1, text: "hello world" }],
    text: "hello world",
    duration: 1,
  });
  diarDeferred.resolve([{ start: 0, end: 1, speaker: "raw-speaker" }]);
  const result = await processing;

  assert.equal(result.utterances[0].speaker, "SPEAKER_00");
  assert.equal(result.utterances[0].text, "hello world");
  assert.equal(result.numSpeakers, 1);
  assert.deepEqual(partial, ["partial"]);
  assert.deepEqual(events, ["asr", "diarization", "align"]);
  await pipeline.dispose();
});

test("independent transcribe and diarize methods invoke only their stage", async () => {
  let diarCalled = false;
  const pipeline = new Pipeline({
    asrStage: fakeAsr(),
    diarizationStage: {
      diarize: async () => {
        diarCalled = true;
        return [{ start: 0, end: 1, speaker: "A" }];
      },
      dispose: async () => {},
    },
  });

  const transcription = await pipeline.transcribe(audio, { language: "en" });
  assert.equal(transcription.text, "hello");
  assert.equal(diarCalled, false);
  const segments = await pipeline.diarize(audio);
  assert.equal(segments[0].speaker, "A");
  await pipeline.dispose();
});

test("a failed stage aborts its sibling and preserves stage error context", async () => {
  let siblingAborted = false;
  const pipeline = new Pipeline({
    asrStage: {
      transcribe: async () => {
        throw new Error("model failed");
      },
      dispose: async () => {},
    },
    diarizationStage: {
      diarize: (_audio, _options, hooks) =>
        new Promise((_resolve, reject) => {
          hooks.signal?.addEventListener("abort", () => {
            siblingAborted = true;
            reject(new Error("cancelled"));
          });
        }),
      dispose: async () => {},
    },
  });

  await assert.rejects(
    () => pipeline.process(audio),
    (error: unknown) => {
      assert.ok(error instanceof PipelineStageError);
      assert.equal(error.stage, "asr");
      assert.match(error.message, /model failed/);
      return true;
    },
  );
  assert.equal(siblingAborted, true);
  await pipeline.dispose();
});

test("Pipeline rejects concurrent work and dispose aborts active work", async () => {
  const pending = deferred<AsrResult>();
  let aborted = false;
  const pipeline = new Pipeline({
    asrStage: {
      transcribe: (_audio, _options, hooks) => {
        hooks.signal?.addEventListener("abort", () => {
          aborted = true;
          pending.reject(new Error("cancelled"));
        });
        return pending.promise;
      },
      dispose: async () => {},
    },
    diarizationStage: fakeDiarization,
  });

  const processing = pipeline.transcribe(audio);
  await assert.rejects(() => pipeline.transcribe(audio), /already running/);
  const disposing = pipeline.dispose();
  await assert.rejects(() => processing);
  await disposing;
  assert.equal(aborted, true);
  await assert.rejects(() => pipeline.transcribe(audio), /disposed/);
});
