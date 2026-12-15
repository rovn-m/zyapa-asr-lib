# API reference

Package entry points:

```ts
import { Pipeline, AsrEngine, DiarizationEngine } from "@zil-digital/zyapa-asr";
import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser";
import { createNodePipeline, readWavFile } from "@zil-digital/zyapa-asr/node";
```

The root and browser entries do not import Node filesystem modules. The Node entry imports `node:fs/promises` and `onnxruntime-node` lazily.

## Audio contract

### `PcmAudio`

```ts
interface PcmAudio {
  samples: Float32Array; // mono floating-point PCM, typically [-1, 1]
  sampleRate: number; // samples per second
}
```

`prepareAudio()` rejects empty input, invalid sample rates, and non-finite samples. It applies `limitSeconds` and linearly resamples to 16 kHz. Input is never mutated. Untruncated 16 kHz input is reused without copying.

### Browser input

`BrowserPipeline` accepts `PcmAudio`, `Blob` (including `File`), or `ArrayBuffer`. Encoded audio is decoded and downmixed using `AudioContext` and `OfflineAudioContext`.

### Node input

`createNodePipeline()` accepts `PcmAudio`. `readWavFile(path)` and `decodeWavPcm16(bytes)` support uncompressed PCM16 RIFF/WAVE with one or more channels. Other sample rates are resampled by the pipeline.

## High-level methods

All methods accept `Partial<ProcessOptions>` plus callbacks and an optional `AbortSignal`.

```ts
pipeline.process(audio, options): Promise<TranscriptionResult>
pipeline.transcribe(audio, options): Promise<AsrResult>
pipeline.diarize(audio, options): Promise<DiarSegment[]>
pipeline.dispose(): Promise<void>
```

`process()` prepares one PCM buffer, starts ASR and diarization concurrently, then aligns the results. A failure in either branch aborts the sibling branch. Underlying ONNX/Whisper calls cannot always be interrupted while already executing; cancellation is checked between model loads, windows, and embedding calls.

A pipeline instance runs **one operation at a time**. Create separate instances for independent concurrent recordings. Calling `dispose()` aborts active work and releases cached ASR, segmentation, and NeMo resources. A disposed instance cannot be reused.

## Options

```ts
interface ProcessOptions {
  numSpeakers: number | null;
  language: string | null;
  asrModel: "tiny" | "base" | "small" | "large-v3-turbo";
  backend: "auto" | "webgpu" | "wasm";
  segQuality: "auto" | "fp32" | "fp16" | "q8";
  clusterThreshold: number; // 0..2
  limitSeconds: number | null;
  mergeGap: number; // >= 0
  seed: number | null; // uint32 or null
}
```

Defaults are exported as `DEFAULT_PROCESS_OPTIONS`; see the table in [README](../README.md#main-options). `resolveProcessOptions()` validates values before inference.

`segQuality: "auto"` selects:

- duration ≤ 120 seconds: `fp32`;
- 120 < duration ≤ 1800 seconds: `fp16`;
- duration > 1800 seconds: `q8`.

## Results

### `AsrResult`

- `chunks`: chronological `{ start, end, text, speaker? }` entries; times are seconds.
- `text`: chunks joined with spaces.
- `duration`: processed duration in seconds.
- `language`: requested language, or `undefined` when auto-detection was requested. The current wrapper does not infer a detected language code.

The chunked ASR API requires timestamped Whisper chunks. Text returned without `chunks` is not assigned fabricated timestamps.

### `TranscriptionResult`

- `utterances`: ASR chunks merged by assigned speaker and `mergeGap`.
- `diarization`: original diarization intervals with normalized labels.
- `numSpeakers`: number of labels present in `speakerStats`.
- `duration`: processed input duration in seconds.
- `speakerStats`: `totalTime` is the sum of diarization interval durations (overlaps are not deduplicated); `wordCount` counts whitespace-delimited tokens.

Speaker labels are normalized to `SPEAKER_00`, `SPEAKER_01`, … in order of first appearance. `Utterance.words` contains timed ASR chunks by default, not individual words.

## Progress and partial output

```ts
await pipeline.process(audio, {
  onProgress(event) {
    switch (event.type) {
      case "decode":
      case "asr":
      case "align":
        console.log(event.type, event.progress);
        break;
      case "model":
        console.log(event.model, event.file, event.loaded, event.total);
        break;
      case "diarization":
        console.log(event.phase, event.index, event.total, event.progress);
        break;
    }
  },
  onPartialResult(chunks) {
    // A new array containing all ASR chunks accumulated so far.
    renderPartialTranscript(chunks);
  },
});
```

Event variants:

| `type`        | Important fields                         |
| ------------- | ---------------------------------------- |
| `decode`      | `progress` from 0 to 1; browser only.    |
| `model`       | `model`, `progress                       | null`, optional `file`, `loaded`, `total`, `status`. |
| `asr`         | Trusted-window `progress` from 0 to 1.   |
| `diarization` | `phase`, `progress                       | null`, optional `index`and`total`.                   |
| `align`       | `progress: 1` after result construction. |

Diarization phases are `seg-load`, `seg-window`, `embed`, `cluster`, and `done`. Events contain no localized UI strings.

## Errors and cancellation

- `AudioValidationError`: invalid PCM or duration limit.
- `OptionsValidationError`: invalid processing option.
- `PipelineStageError`: has `stage` (`decode`, `asr`, `diarization`, or `align`) and preserves the original `cause`.
- `OperationAbortedError`: `name === "AbortError"`.

```ts
const controller = new AbortController();
const pending = pipeline.process(audio, { signal: controller.signal });
controller.abort();
await pending; // rejects; already-running native inference may finish first
```

Always use `try/finally` with `dispose()` after processing.

## Alignment APIs

```ts
assignSpeaker(chunk, diarization): string | null
mergeAsrDiar(chunks, diarization, gap = 1): Utterance[]
buildResult(chunks, diarization, duration, gap = 1, fixedSpeakers?): TranscriptionResult
alignTranscription // alias of buildResult
```

Input ASR chunks must be chronological. A preassigned `chunk.speaker` overrides diarization. With no overlap, the nearest diarization segment is used. `fixedSpeakers` preserves selected labels during normalization. An optional opaque `chunk.channel` is preserved and prevents merging adjacent chunks from different channels.

## ASR APIs

```ts
const engine = new AsrEngine({
  modelIds: { tiny: "my-org/my-whisper-tiny" },
  revision: "commit-sha",
  pipelineOptions: { local_files_only: true },
});

const pipe = await engine.getPipeline("tiny", "wasm");
const chunks = await transcribeChunked(pipe, samples, 16_000, "en", onProgress, {
  signal,
});
await engine.dispose();
```

`runWhisper()` exposes the common decoding parameters. `detectDevice()`, `pickDtype()`, `deloop()`, and `MODEL_IDS` are also exported. Each `AsrEngine` owns its model cache; no Transformers.js global environment flags are changed.

## Diarization APIs

```ts
const engine = new DiarizationEngine({
  segmentationModelId: "onnx-community/pyannote-segmentation-3.0",
  revision: "commit-sha",
  segmentationOptions: { local_files_only: true },
  logger: console.debug,
});

const segments = await engine.run(samples16k, diarDeps, {
  numSpeakers: null,
  clusterThreshold: 0.6,
  segQuality: "auto",
  seed: 42,
});
await engine.dispose();
```

`runDiarization()` is a one-shot wrapper that creates and disposes its own `DiarizationEngine`. Reuse an engine for multiple recordings to avoid reloading pyannote. `DiarDeps` injects the ONNX Tensor constructor and initialized NeMo session, allowing the same algorithm to run with `onnxruntime-web`, `onnxruntime-node`, or a test double.

`createSeededRandom()` and `resolveSegDtype()` are public helpers. Changing `segQuality` reloads only that engine's segmentation model. There is no global `setSegDtype` or debug flag.
