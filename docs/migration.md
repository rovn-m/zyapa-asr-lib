# Migrating the Zyapa ASR application

The product should keep its UI, localization, exporters, live capture, storage, and deployment configuration. Replace only the reusable algorithms and model lifecycle with library imports.

## Import mapping

| Product module                                | Library replacement                                                                                                                                          |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/pipeline/asr.ts`                         | Root exports: `AsrEngine`, `runWhisper`, `transcribeChunked`, `detectDevice`, `pickDtype`, `deloop`, `MODEL_IDS`.                                            |
| `src/pipeline/segment-embed-cluster.ts`       | `DiarizationEngine` for reusable instances or `runDiarization` for one-shot work.                                                                            |
| `src/pipeline/align.ts`                       | `assignSpeaker`, `mergeAsrDiar`, `buildResult`, `alignTranscription`.                                                                                        |
| `src/pipeline/decode.ts`                      | `decodeToMono16k` from `@zil-digital/zyapa-asr/browser`.                                                                                                     |
| `src/types.ts`                                | Root `ProcessOptions`, `AsrChunk`, `AsrResult`, `DiarSegment`, `TranscriptionResult`, and related types. Product-only UI/live types stay in the application. |
| `page.tsx` ASR + diarization orchestration    | `BrowserPipeline.process()`, or an application-owned worker calling it.                                                                                      |
| `transcribe.ts` / `diarize.ts` worker facades | Thin application workers around the browser adapter, or direct `BrowserPipeline` calls.                                                                      |
| `test/helpers/nemo-node.ts`                   | `createNodePipeline` or `NodeDiarizationRuntime`.                                                                                                            |
| `setSegDtype()`                               | `segQuality` in processing options / `DiarizationRunOptions`.                                                                                                |
| `setDiarDebug()`                              | `logger` in `DiarizationEngineConfig`.                                                                                                                       |
| `DEFAULT_OPTIONS`                             | `DEFAULT_PROCESS_OPTIONS` (also adds `mergeGap` and `seed`).                                                                                                 |

## Product worker example

Keep `new Worker(new URL(...))` in the product because its bundler and COOP/COEP settings are application-specific. The worker itself can be thin:

```ts
/// <reference lib="webworker" />
import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser";

const pipeline = createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  ortWasmBaseUrl: "/ort/",
});

self.onmessage = async (
  event: MessageEvent<{
    samples: Float32Array;
    sampleRate: number;
    language: string | null;
  }>,
) => {
  try {
    const result = await pipeline.process(event.data, {
      language: event.data.language,
      seed: 42,
      onProgress: (progress) => self.postMessage({ type: "progress", progress }),
      onPartialResult: (chunks) => self.postMessage({ type: "partial", chunks }),
    });
    self.postMessage({ type: "result", result });
  } catch (error) {
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};

self.addEventListener("unload", () => {
  void pipeline.dispose();
});
```

Transfer a **copy** of the PCM buffer if the main thread still needs it for the waveform or another worker. The library itself never detaches the input buffer.

See [examples/browser-worker.ts](../examples/browser-worker.ts) for a protocol-neutral starting point. Translate neutral progress events in the application rather than importing product i18n into the library.

## Replacing page-level orchestration

Before, the product applied `limitSeconds`, copied PCM for two workers, used `Promise.all`, and called `buildResult`. With a single worker, the equivalent is:

```ts
const result = await pipeline.process(
  { samples, sampleRate },
  {
    ...options,
    onProgress: (event) => mapToProductProgress(event),
    onPartialResult: (chunks) => renderPartial(chunks),
  },
);
```

If the product keeps separate ASR and diarization workers, use `pipeline.transcribe()` in one and `pipeline.diarize()` in the other, then call `alignTranscription()` in the main thread. `BrowserPipeline.process()` already runs both branches concurrently **within one worker**; running separate workers additionally may increase peak memory.

## Live mode compatibility

Do not fork ASR utilities for live transcription. The root entry still exposes:

- `runWhisper()` for a single ≤30-second window;
- `transcribeChunked()` for file/batch processing;
- `deloop()`, `pickDtype()`, `detectDevice()`;
- `assignSpeaker()` and `buildResult()` for finalization.

Live-only channel union types, `ME`, capture, VAD, ring buffers, OPFS, and hallucination filtering remain product code. A known speaker can still be supplied as `AsrChunk.speaker`; `buildResult(..., fixedSpeakers)` preserves labels such as the product's `ME`. The optional `AsrChunk.channel` accepts the product's channel value as an opaque string, preserves it on utterances, and prevents cross-channel merging.

## Lifecycle and behavior changes to account for

1. **Instance ownership:** model caches belong to `AsrEngine`, `DiarizationEngine`, and runtime instances, not module globals.
2. **No global HF policy:** `env.allowLocalModels = false` is not set. Configure local/remote behavior with engine options.
3. **Explicit NeMo location:** replace hardcoded `/models/nemo_titanet_large.onnx` with `nemoModelUrl` or `nemoModelPath`.
4. **Explicit ORT version:** install `onnxruntime-node@1.30.0` (aligned with Transformers.js 4.3.2) and a compatible `onnxruntime-web`; serve WASM from the same web version. Do not retain an unversioned vendored WASM blob or mix native ORT versions in one Node process.
5. **Cancellation:** pass an `AbortSignal`; `dispose()` aborts active work and releases resources.
6. **One operation per instance:** use separate instances for separate recordings.
7. **Determinism:** set `seed` for reproducible clustering. `seed: null` retains unseeded `Math.random` behavior.
8. **Unicode de-looping:** repeated-token cleanup now handles Cyrillic as well as ASCII.
9. **No detached buffers:** application worker code remains responsible for transferable semantics.

## Suggested migration sequence

1. Install the tagged library and the matching ORT peer in the product.
2. Move the existing quality fixture runner to the library's opt-in quality flow and record a baseline on the private fixture.
3. Replace pure alignment and ASR utilities first.
4. Replace diarization while keeping the existing worker shell.
5. Replace page-level orchestration last, after comparing DER/WER and browser behavior.
6. Remove duplicated product modules only after the full application test suite passes.

The product's real recording and golden transcript are not redistributed with this library. Keep them in an authorized private quality suite unless publication rights are confirmed separately.
