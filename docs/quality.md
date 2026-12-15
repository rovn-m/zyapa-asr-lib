# Quality evaluation

Fast unit and contract tests use synthetic data and injected model doubles. They do not download Whisper, pyannote, or NeMo and do not claim recognition quality.

The opt-in runner evaluates the complete Node pipeline on a **local, authorized** PCM16 WAV and a JSON reference. No real voice recording or transcript is bundled.

## Reference format

```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "speaker": "speaker-a",
      "text": "Reference transcript for this interval"
    }
  ]
}
```

Times are seconds. Keep reference segments chronological. DER uses optimal speaker-label mapping and a 0.25-second collar by default. WER normalizes case, punctuation, whitespace, and Russian `ё` → `е`.

## Run

```bash
export ZYAPA_QUALITY_WAV=/private/fixtures/meeting.wav
export ZYAPA_QUALITY_GOLD=/private/fixtures/meeting.json
export ZYAPA_NEMO_MODEL=/private/models/nemo_en_titanet_large.onnx

npm run test:quality
```

The runner downloads Whisper and pyannote through Transformers.js unless they are cached. It prints JSON containing DER components, WER components, duration, estimated/reference speaker counts, fixture paths, model revisions, the NeMo SHA-256, and runtime versions.

Optional settings:

| Variable                              | Default              | Purpose                                                   |
| ------------------------------------- | -------------------- | --------------------------------------------------------- |
| `ZYAPA_QUALITY_LANGUAGE`              | `ru`                 | ASR language; set an empty string for auto-detection.     |
| `ZYAPA_QUALITY_MODEL`                 | `large-v3-turbo`     | Whisper model size.                                       |
| `ZYAPA_QUALITY_NUM_SPEAKERS`          | auto                 | Positive integer for a known speaker count.               |
| `ZYAPA_QUALITY_SEED`                  | `42`                 | Reproducible clustering seed.                             |
| `ZYAPA_QUALITY_ASR_REVISION`          | Pinned per-model SHA | Override the Whisper revision.                            |
| `ZYAPA_QUALITY_SEGMENTATION_REVISION` | Pinned pyannote SHA  | Override the segmentation revision.                       |
| `ZYAPA_NEMO_SHA256`                   | Known TitaNet SHA    | Verify the exact NeMo bytes; override for a custom model. |
| `ZYAPA_QUALITY_SEG_QUALITY`           | `auto`               | `auto`, `fp32`, `fp16`, or `q8`.                          |
| `ZYAPA_QUALITY_LIMIT_SECONDS`         | full input           | Evaluate only the beginning.                              |
| `ZYAPA_QUALITY_DER_MAX`               | unset                | Fail when DER exceeds this threshold.                     |
| `ZYAPA_QUALITY_WER_MAX`               | unset                | Fail when WER exceeds this threshold.                     |

Example with explicit thresholds:

```bash
ZYAPA_QUALITY_DER_MAX=0.30 ZYAPA_QUALITY_WER_MAX=0.25 npm run test:quality
```

Thresholds are dataset-specific. Do not reuse historical product thresholds as a general claim about this package. Store the model revision, runtime versions, seed, fixture provenance, and complete JSON output with every reported result.

## Metrics caveats

- DER is frame-based in this lightweight runner and is not a replacement for the official `pyannote.metrics` implementation.
- `totalTime` in the pipeline result is not a DER metric and does not deduplicate overlap.
- Automatic speaker-count errors and boundary errors should be reviewed alongside the aggregate DER.
- A successful run with an LFS pointer instead of a real ONNX file is impossible: validate the model checksum before evaluation.

## Release verification tiers

1. Always: lint, typecheck, unit/contract tests, build, packed-artifact smoke test.
2. Before numerical changes: authorized real-model DER/WER on the relevant private or redistributable datasets.
3. Before browser releases: real-browser WebGPU and WASM tests, model self-hosting, worker integration, memory profiling, and target mobile devices.

This repository's ordinary CI intentionally runs only tier 1.
