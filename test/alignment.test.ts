import assert from "node:assert/strict";
import test from "node:test";

import { assignSpeaker, buildResult, mergeAsrDiar } from "../src/alignment.js";
import type { AsrChunk, DiarSegment } from "../src/types.js";

test("assignSpeaker uses maximum total overlap and nearest segment as fallback", () => {
  const diarization: DiarSegment[] = [
    { start: 0, end: 2, speaker: "A" },
    { start: 3, end: 4, speaker: "A" },
    { start: 2, end: 3, speaker: "B" },
  ];

  assert.equal(assignSpeaker({ start: 0.5, end: 3.5 }, diarization), "A");
  assert.equal(assignSpeaker({ start: 10, end: 11 }, diarization), "A");
  assert.equal(assignSpeaker({ start: 0, end: 1 }, []), null);
});

test("mergeAsrDiar preserves known speakers and splits on speaker or gap", () => {
  const chunks: AsrChunk[] = [
    { start: 0, end: 1, text: "hello", speaker: "KNOWN" },
    { start: 1.5, end: 2, text: "again", speaker: "KNOWN" },
    { start: 3.1, end: 4, text: "new turn" },
    { start: 4.2, end: 5, text: "other speaker" },
  ];
  const diarization: DiarSegment[] = [
    { start: 0, end: 4, speaker: "A" },
    { start: 4, end: 5, speaker: "B" },
  ];

  const utterances = mergeAsrDiar(chunks, diarization, 1);

  assert.equal(utterances.length, 3);
  assert.deepEqual(utterances[0], {
    start: 0,
    end: 2,
    speaker: "KNOWN",
    text: "hello again",
    words: [
      { t0: 0, t1: 1, w: "hello" },
      { t0: 1.5, t1: 2, w: "again" },
    ],
  });
  assert.equal(utterances[1].speaker, "A");
  assert.equal(utterances[2].speaker, "B");
});

test("buildResult renames labels by appearance and computes statistics", () => {
  const result = buildResult(
    [
      { start: 0, end: 1, text: "one two" },
      { start: 2, end: 3, text: "three" },
    ],
    [
      { start: 0, end: 1, speaker: "cluster-B" },
      { start: 2, end: 4, speaker: "cluster-A" },
    ],
    4,
  );

  assert.deepEqual(
    result.utterances.map((utterance) => utterance.speaker),
    ["SPEAKER_00", "SPEAKER_01"],
  );
  assert.deepEqual(result.speakerStats, {
    SPEAKER_00: { totalTime: 1, wordCount: 2 },
    SPEAKER_01: { totalTime: 2, wordCount: 1 },
  });
  assert.equal(result.numSpeakers, 2);
  assert.equal(result.duration, 4);
});

test("buildResult keeps explicitly fixed speaker labels", () => {
  const result = buildResult(
    [{ start: 0, end: 1, text: "mine", speaker: "ME" }],
    [{ start: 0, end: 1, speaker: "cluster-A" }],
    1,
    1,
    new Set(["ME"]),
  );

  assert.equal(result.utterances[0].speaker, "ME");
  assert.equal(result.diarization[0].speaker, "SPEAKER_00");
});

test("mergeAsrDiar does not merge chunks from different optional channels", () => {
  const utterances = mergeAsrDiar(
    [
      { start: 0, end: 1, text: "mic", speaker: "ME", channel: "mic" },
      { start: 1.1, end: 2, text: "meeting", speaker: "ME", channel: "meeting" },
    ],
    [],
  );

  assert.equal(utterances.length, 2);
  assert.equal(utterances[0].channel, "mic");
  assert.equal(utterances[1].channel, "meeting");
});

test("buildResult does not reuse reserved fixed labels for other speakers", () => {
  const result = buildResult(
    [
      { start: 0, end: 1, text: "fixed", speaker: "SPEAKER_00" },
      { start: 2, end: 3, text: "other" },
    ],
    [
      { start: 0, end: 1, speaker: "SPEAKER_00" },
      { start: 2, end: 3, speaker: "raw-other" },
    ],
    3,
    1,
    new Set(["SPEAKER_00"]),
  );

  assert.deepEqual(
    result.utterances.map((utterance) => utterance.speaker),
    ["SPEAKER_00", "SPEAKER_01"],
  );
  assert.equal(result.numSpeakers, 2);
});
