import assert from "node:assert/strict";
import test from "node:test";

import { AudioValidationError, prepareAudio } from "../src/audio.js";

test("prepareAudio preserves 16 kHz mono PCM without copying", () => {
  const samples = new Float32Array([0, 0.25, -0.25, 1]);
  const audio = prepareAudio({ samples, sampleRate: 16_000 });

  assert.equal(audio.samples, samples);
  assert.equal(audio.sampleRate, 16_000);
  assert.equal(audio.duration, samples.length / 16_000);
});

test("prepareAudio linearly resamples PCM to 16 kHz", () => {
  const audio = prepareAudio({
    samples: new Float32Array([0, 1, 0]),
    sampleRate: 8_000,
  });

  assert.equal(audio.sampleRate, 16_000);
  assert.equal(audio.samples.length, 6);
  assert.deepEqual(Array.from(audio.samples), [0, 0.5, 1, 0.5, 0, 0]);
});

test("prepareAudio applies limitSeconds before resampling", () => {
  const audio = prepareAudio(
    {
      samples: new Float32Array([0, 1, 0, -1, 0]),
      sampleRate: 8_000,
    },
    { limitSeconds: 1 / 8_000 },
  );

  assert.equal(audio.samples.length, 2);
  assert.equal(audio.duration, 1 / 8_000);
});

test("prepareAudio rejects empty, non-finite and invalid inputs", () => {
  assert.throws(
    () => prepareAudio({ samples: new Float32Array(), sampleRate: 16_000 }),
    AudioValidationError,
  );
  assert.throws(
    () => prepareAudio({ samples: new Float32Array([0]), sampleRate: 0 }),
    AudioValidationError,
  );
  assert.throws(
    () => prepareAudio({ samples: new Float32Array([Number.NaN]), sampleRate: 16_000 }),
    AudioValidationError,
  );
  assert.throws(
    () =>
      prepareAudio(
        { samples: new Float32Array([0]), sampleRate: 16_000 },
        { limitSeconds: 0 },
      ),
    AudioValidationError,
  );
});
