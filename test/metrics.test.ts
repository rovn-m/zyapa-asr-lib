import assert from "node:assert/strict";
import test from "node:test";

import { computeDER } from "../quality/metrics.js";
import { normalizeText, wer } from "../quality/wer.js";

test("WER normalizes text and reports edit operations", () => {
  assert.equal(normalizeText("  Привет, ёж! "), "привет еж");
  assert.equal(wer("Привет, мир!", "привет мир").wer, 0);
  assert.deepEqual(wer("one two", "one three"), {
    wer: 0.5,
    sub: 1,
    del: 0,
    ins: 0,
    refWords: 2,
  });
});

test("DER maps arbitrary speaker labels and detects missed speech", () => {
  const reference = [{ start: 0, end: 1, speaker: "A" }];
  assert.equal(
    computeDER(reference, [{ start: 0, end: 1, speaker: "different" }], { collar: 0 }).der,
    0,
  );
  assert.equal(computeDER(reference, [], { collar: 0 }).der, 1);
});

test("DER counts unmatched speakers as false alarms", () => {
  const result = computeDER(
    [{ start: 0, end: 1, speaker: "expected" }],
    [
      { start: 0, end: 1, speaker: "expected" },
      { start: 1, end: 2, speaker: "unexpected" },
    ],
    { collar: 0 },
  );
  assert.equal(result.falseAlarm, 1);
  assert.equal(result.der, 1);
});
