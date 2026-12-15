import assert from "node:assert/strict";
import test from "node:test";

import {
  DEFAULT_PROCESS_OPTIONS,
  OptionsValidationError,
  resolveProcessOptions,
} from "../src/options.js";

test("resolveProcessOptions applies documented defaults", () => {
  assert.deepEqual(resolveProcessOptions(), DEFAULT_PROCESS_OPTIONS);
  assert.deepEqual(resolveProcessOptions({ language: "ru", numSpeakers: 2 }), {
    ...DEFAULT_PROCESS_OPTIONS,
    language: "ru",
    numSpeakers: 2,
  });
});

test("resolveProcessOptions rejects invalid values", () => {
  assert.throws(() => resolveProcessOptions({ numSpeakers: 0 }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ numSpeakers: 1.5 }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ clusterThreshold: -0.1 }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ clusterThreshold: 2.1 }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ mergeGap: -1 }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ limitSeconds: 0 }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ language: " " }), OptionsValidationError);
  assert.throws(() => resolveProcessOptions({ seed: 1.5 }), OptionsValidationError);
});
