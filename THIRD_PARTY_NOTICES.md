# Third-party notices

The library source and npm tarball do not vendor third-party binaries, model weights, voice recordings, or dependency bundles. The following projects are used as npm dependencies or optional peers and retain their own licenses.

## Runtime dependencies

| Project                                                                                               | Role                                         | License declared by the inspected package |
| ----------------------------------------------------------------------------------------------------- | -------------------------------------------- | ----------------------------------------- |
| [Transformers.js](https://github.com/huggingface/transformers.js) (`@huggingface/transformers@4.3.2`) | Whisper and pyannote inference/model loading | Apache-2.0                                |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (`onnxruntime-web`)                      | Browser NeMo inference                       | MIT                                       |
| [ONNX Runtime Node](https://github.com/microsoft/onnxruntime) (`onnxruntime-node@1.30.0`)             | Node NeMo inference                          | MIT                                       |

When installing or bundling dependencies, review the complete dependency tree and preserve all license texts and notices required by the selected artifact. Development-only dependencies are not part of the runtime package contract.

## Models

Models are downloaded or supplied separately and are not covered by this library's MIT license:

- Whisper ONNX Community conversions and their OpenAI upstream models;
- pyannote segmentation 3.0 and its ONNX Community conversion;
- NVIDIA TitaNet-Large and any ONNX conversion/mirror used by the application.

Sources, pinned revisions where available, the known NeMo SHA-256, and license metadata are documented in [docs/models.md](docs/models.md).

## Test material

Unit tests use generated PCM and injected runtime doubles. No real voice fixture, golden transcript, company logo, or product asset is redistributed.
