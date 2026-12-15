# Zyapa ASR

[![CI](https://github.com/rovn-m/zyapa-asr-lib/actions/workflows/ci.yml/badge.svg)](https://github.com/rovn-m/zyapa-asr-lib/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Reusable TypeScript core for **Whisper speech recognition and speaker diarization**, extracted from the Zyapa ASR product by [ZIL.digital](https://zil.digital).

The package runs transcription and diarization locally in a browser or in Node.js. It is a library, not a ready-made meeting application: UI, recording, live meetings, localization, and transcript export stay in the host application.

## Features

- Whisper `tiny`, `base`, `small`, and `large-v3-turbo` through Transformers.js.
- Overlapping ASR windows: 20 seconds of trusted audio plus up to 5 seconds of context on each side.
- Speaker diarization: pyannote segmentation → NeMo TitaNet embeddings → duration-weighted spherical k-means.
- Automatic speaker-count estimation with average-linkage agglomerative clustering.
- Browser and Node entry points with lazy runtime/model loading.
- Structured progress, partial ASR chunks, cancellation, deterministic clustering with an optional seed, and explicit cleanup.
- Independent transcription, diarization, and alignment APIs for custom pipelines.
- No model weights, recordings, product UI, or private Git history bundled with the package.

## Requirements

- **Node.js `^18.17.0`, `^20.3.0`, or `>=21.0.0`** for the Node adapter (CI covers 18.17.0, 20, and 22).
- A modern browser with Web Audio for encoded-audio decoding. WebGPU is optional; WASM is the fallback.
- One of the optional runtime peers:
  - `onnxruntime-web` for browsers;
  - `onnxruntime-node` for Node.js.
- Network access on first use unless all models and runtime assets are already available locally.

> **Privacy:** audio is processed by the local runtime. This library does not upload recordings or transcripts. Model downloads and any external decoding service chosen by the host application are separate network operations.

## Installation

Until the npm registry release, install the tagged GitHub artifact:

```bash
# Browser
npm install github:rovn-m/zyapa-asr-lib#v0.1.0 onnxruntime-web

# Node.js
npm install github:rovn-m/zyapa-asr-lib#v0.1.0 onnxruntime-node@1.30.0
```

After the npm release, the package name will be:

```bash
npm install @zil-digital/zyapa-asr onnxruntime-web   # browser
npm install @zil-digital/zyapa-asr onnxruntime-node@1.30.0  # Node.js
```

## Browser quickstart

Serve the NeMo ONNX model from your application or use a CORS-enabled model URL. See [Models and assets](docs/models.md) for a known artifact, checksum, licensing, and self-hosting instructions.

```ts
import { NEMO_TITANET_LARGE_SHA256 } from "@zil-digital/zyapa-asr";
import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser";

const pipeline = createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
  // Optional when self-hosting ONNX Runtime Web assets:
  // ortWasmBaseUrl: "/ort/",
});

try {
  const result = await pipeline.process(file, {
    language: "ru",
    asrModel: "large-v3-turbo",
    backend: "auto",
    numSpeakers: null,
    seed: 42,
    onProgress(event) {
      console.log(event);
    },
    onPartialResult(chunks) {
      console.log("Partial ASR:", chunks);
    },
  });

  console.log(result.utterances);
  console.log(result.speakerStats);
} finally {
  await pipeline.dispose();
}
```

`file` can be a `File`, `Blob`, `ArrayBuffer`, or `{ samples: Float32Array, sampleRate }`. Encoded input is decoded with Web Audio. Heavy inference should run inside a Web Worker owned by your application; see [the worker example](examples/browser-worker.ts).

## Node.js quickstart

The Node adapter accepts PCM. A small PCM16 WAV reader is included; MP3 and other compressed formats require an external decoder.

```ts
import { fileURLToPath } from "node:url";
import { NEMO_TITANET_LARGE_SHA256 } from "@zil-digital/zyapa-asr";
import { createNodePipeline, readWavFile } from "@zil-digital/zyapa-asr/node";

const pipeline = createNodePipeline({
  nemoModelPath: fileURLToPath(new URL("./models/nemo_en_titanet_large.onnx", import.meta.url)),
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
});

try {
  const audio = await readWavFile("meeting.wav");
  const result = await pipeline.process(audio, {
    language: "ru",
    numSpeakers: null,
    seed: 42,
  });
  console.log(JSON.stringify(result, null, 2));
} finally {
  await pipeline.dispose();
}
```

## Result shape

```json
{
  "utterances": [
    {
      "start": 0.0,
      "end": 2.4,
      "speaker": "SPEAKER_00",
      "text": "Recognized text",
      "words": [{ "t0": 0.0, "t1": 2.4, "w": "Recognized text" }]
    }
  ],
  "diarization": [{ "start": 0.0, "end": 2.4, "speaker": "SPEAKER_00" }],
  "numSpeakers": 1,
  "duration": 2.4,
  "speakerStats": {
    "SPEAKER_00": { "totalTime": 2.4, "wordCount": 2 }
  }
}
```

`words` retains the original product field name, but default Whisper output is **chunk-level**, not word-level: each entry contains a complete ASR chunk.

## Main options

| Option             | Default          | Meaning                                                                                           |
| ------------------ | ---------------- | ------------------------------------------------------------------------------------------------- |
| `language`         | `null`           | Whisper language code; `null` enables auto-detection.                                             |
| `asrModel`         | `large-v3-turbo` | Whisper model size.                                                                               |
| `backend`          | `auto`           | `auto`, `webgpu`, or `wasm`; Node accepts only `auto`/`wasm` and maps ASR to Transformers.js CPU. |
| `numSpeakers`      | `null`           | Exact speaker count or automatic estimation, capped at 8.                                         |
| `clusterThreshold` | `0.6`            | Average cosine-distance threshold for automatic speaker count.                                    |
| `segQuality`       | `auto`           | `fp32` up to 120 s, `fp16` up to 1800 s, then `q8`; or choose explicitly.                         |
| `limitSeconds`     | `null`           | Process only the beginning of the recording.                                                      |
| `mergeGap`         | `1`              | Maximum pause, in seconds, when joining adjacent utterances.                                      |
| `seed`             | `null`           | Unsigned 32-bit k-means seed; `null` uses `Math.random`.                                          |

## Independent stages and low-level hooks

```ts
const asr = await pipeline.transcribe(audio, { language: "en" });
const speakers = await pipeline.diarize(audio, { numSpeakers: 2 });
```

The root entry point also exports `AsrEngine`, `DiarizationEngine`, `transcribeChunked`, `runWhisper`, `runDiarization`, `assignSpeaker`, `mergeAsrDiar`, and `alignTranscription`. These hooks allow the original product's live mode and custom applications to reuse individual algorithms without forking the package.

See [API reference](docs/api.md) for events, errors, cancellation, lifecycle, and dependency injection.

## Limitations

- This is an **offline/file pipeline**, not a real-time meeting or microphone API.
- An ASR chunk receives one speaker by maximum overlap. Overlapping speech is preserved in diarization intervals but is not represented as multiple speakers inside one utterance.
- Default timestamps are chunk-level, not word-level.
- Automatic speaker estimation is capped at eight and can be unstable on short clips or similar voices. Specify `numSpeakers` when it is known.
- Whisper determines language coverage. TitaNet is a speaker-embedding model, not a language-identification model.
- Large models require substantial RAM/VRAM. Running ASR and diarization concurrently increases peak memory usage.
- Only PCM16 WAV decoding is included for Node. Browser decoding depends on the formats supported by that browser's Web Audio implementation.
- No DER/WER score is claimed for this extracted revision without running the opt-in quality suite on a redistributable evaluation set.

## Documentation

- [API reference](docs/api.md)
- [Architecture](docs/architecture.md)
- [Models, caching, checksums, and licenses](docs/models.md)
- [Migration from the Zyapa ASR application](docs/migration.md)
- [Quality evaluation](docs/quality.md)
- [Русское руководство](docs/README.ru.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## License

Library code is available under the [MIT License](LICENSE), copyright 2024–2026 ZIL DIGITAL LLC. Models, ONNX Runtime, Transformers.js, and other third-party artifacts have their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/models.md](docs/models.md).
