# Changelog

All notable changes to this library are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow Semantic Versioning.

## [0.1.0] - 2026-12-15

### Added

- Initial curated MIT-licensed extraction of the Zyapa ASR recognition/diarization core.
- High-level `Pipeline` with parallel ASR and diarization, alignment, progress events, partial ASR output, cancellation, and explicit disposal.
- Browser adapter with Web Audio decoding, lazy ONNX Runtime Web loading, and NeMo URL/buffer support.
- Node adapter with lazy ONNX Runtime Node loading, NeMo path/buffer support, and PCM16 WAV helpers.
- Independent `AsrEngine`, `DiarizationEngine`, chunked Whisper, diarization, and alignment APIs.
- Instance-scoped model caches, pinned default model revisions, configurable model IDs/revisions/cache options, optional NeMo SHA-256 verification, and optional seeded clustering.
- PCM validation/resampling and structured validation/stage errors.
- Unicode-aware repeated-token cleanup, including Cyrillic text.
- Synthetic unit/contract tests, product-derived synthetic mel golden coverage, optional private-fixture DER/WER runner, CI, and packed-artifact consumer verification.
- English and Russian usage documentation, model provenance/checksums, and product migration guide.

### Excluded from the public artifact

- Product UI, live meetings, localization, storage, exporters, branding, deployment files, and private Git history.
- Model weights, ORT WASM binaries, real voice recordings, and golden transcripts.

[0.1.0]: https://github.com/rovn-m/zyapa-asr-lib/releases/tag/v0.1.0
