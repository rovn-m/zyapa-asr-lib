# Architecture

## Boundary

```text
Browser File / ArrayBuffer ──► Web Audio adapter ─┐
Node PCM16 WAV ───────────────► WAV adapter ──────┤
PCM (any valid sample rate) ──► prepareAudio() ───┤
                                                  ▼
                                         mono Float32Array, 16 kHz
                                                  │
                         ┌────────────────────────┴────────────────────────┐
                         ▼                                                 ▼
                  AsrEngine                                      DiarizationEngine
                  Transformers.js                                pyannote segmentation
                  Whisper windows                                10-second windows
                  20 s + context                                 silence RMS gate
                         │                                       NeMo log-mel frontend
                         │                                       injected ORT session
                         │                                       AHC speaker-count estimate
                         │                                       weighted spherical k-means
                         ▼                                                 │
                    AsrChunk[]                                        DiarSegment[]
                         └────────────────────────┬────────────────────────┘
                                                  ▼
                                      alignTranscription()
                                                  ▼
                                      TranscriptionResult
```

`Pipeline.process()` owns the shared orchestration that previously lived in the product page. `transcribe()` and `diarize()` expose each branch independently.

## Package layers

- **Root:** audio validation/resampling, options, ASR, diarization, alignment, orchestration, result types, progress, errors, and lifecycle.
- **`/browser`:** Web Audio decoding, ONNX Runtime Web loading, NeMo URL/buffer loading, and `BrowserPipeline`.
- **`/node`:** PCM16 WAV helpers, ONNX Runtime Node loading, NeMo path/buffer loading, and the standard `Pipeline`.

There are no root-level imports of Node filesystem modules. Browser and Node ONNX packages are loaded only when their diarization runtime is first used.

## State and lifecycle

Mutable model state belongs to an instance:

- `AsrEngine` caches one Whisper pipeline and disposes it when the model key changes.
- `DiarizationEngine` caches one pyannote model/dtype combination.
- Browser/Node runtimes cache the NeMo session and release it on disposal or device changes.

Immutable mel windows and filters can be shared. The library does not modify Transformers.js global environment flags. `ortWasmBaseUrl` is an explicit exception because ONNX Runtime Web exposes WASM paths through its own global `env` object.

A `Pipeline` accepts one operation at a time. ASR and diarization for that operation run concurrently. Separate recordings require separate instances. `dispose()` aborts active work and releases resources.

## Numerical behavior retained from the product

- ASR: 20-second trusted windows, 5-second context, center-based deduplication.
- Segmentation: 10-second windows, <0.4-second merge gap, ≥0.5-second output segments.
- Silence gate: fixed RMS floor `0.002`, disabled when fewer than two segments would remain.
- NeMo features: preemphasis `0.97`, 400-sample non-periodic Hann window, hop 160, FFT 512, 80 Slaney mel bins, log guard `2^-24`, per-bin time normalization.
- Speaker count: average-linkage AHC on segments ≥1.5 seconds when at least two exist; maximum 8.
- Final clustering: duration-weighted spherical k-means, 20 restarts, up to 50 iterations, best cosine inertia.

The only intentional behavior improvements are validated input/lifecycle handling, cancellation, Unicode-aware repeated-token cleanup, optional seeded randomness, and explicit model configuration. Real-model quality must be measured separately; see [quality.md](quality.md).

## Workers and bundlers

The portable core has no `self`, `window`, or `Worker` dependency. `BrowserPipeline` references browser constructors only when decoding is requested.

The package deliberately does not hide `new Worker(new URL(...))`: that pattern is a bundler contract, not a universal library API. Applications can place the provided worker example behind their own Vite/Webpack/Next.js integration and COOP/COEP headers.

## Alignment semantics

Each ASR chunk receives the speaker with maximum total overlap, or the nearest speaker when there is no overlap. Consecutive chunks from one speaker are merged when their gap is at most `mergeGap`.

The default output does not perform forced word alignment and does not split an ASR chunk at speaker boundaries. Overlap-aware diarization intervals remain available separately in `result.diarization`.
