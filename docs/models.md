# Models and assets

Model weights are **not included** in the GitHub repository or npm tarball. The MIT license of this library does not relicense models or third-party runtimes. Review the linked upstream terms before use or redistribution.

Metadata and links below were checked on 2026-12-15. Pin immutable revisions for reproducible production deployments.

## Whisper ASR

Default ONNX model IDs and immutable revisions (exported as `MODEL_IDS` and `MODEL_REVISIONS`):

| Size             | Transformers.js model ID                | Default revision                           | Upstream license metadata                                                                                 |
| ---------------- | --------------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| `tiny`           | `onnx-community/whisper-tiny`           | `ff4177021cc41f7db950912b73ea4fdf7d01d8e7` | [OpenAI tiny](https://huggingface.co/openai/whisper-tiny): Apache-2.0                                     |
| `base`           | `onnx-community/whisper-base`           | `27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c` | [OpenAI base](https://huggingface.co/openai/whisper-base): Apache-2.0; ONNX card also declares Apache-2.0 |
| `small`          | `onnx-community/whisper-small`          | `36050c46d777d46dc4b5f43f6d90574fc38f8732` | [OpenAI small](https://huggingface.co/openai/whisper-small): Apache-2.0                                   |
| `large-v3-turbo` | `onnx-community/whisper-large-v3-turbo` | `2f3ff544dec10f61ab7bcc7ba538766300ab5f91` | [OpenAI large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo): MIT                        |

Some ONNX conversion repositories do not declare license metadata even when the upstream model does. This table is not a grant of rights to the conversions; use the linked ONNX model cards to review their contents and terms. `large-v3-turbo` is pinned to the latest revision with a verified complete configuration; the newer `360ebcde…` revision returned 404 for `config.json` during release verification.

Custom IDs and revisions are configured per `AsrEngine`:

```ts
const pipeline = createNodePipeline({
  nemoModelPath: "models/nemo_en_titanet_large.onnx",
  asr: {
    modelIds: { tiny: "onnx-community/whisper-tiny" },
    revision: "ff4177021cc41f7db950912b73ea4fdf7d01d8e7",
  },
});
```

The revision overrides the pinned default for the selected ASR model. Use separate engine configurations when different models need different revisions.

## Pyannote segmentation

Default: [`onnx-community/pyannote-segmentation-3.0`](https://huggingface.co/onnx-community/pyannote-segmentation-3.0). `DEFAULT_SEGMENTATION_REVISION` pins revision `733a93b6473d019a773298e08cefa686894b1854` unless explicitly overridden. Its model card declares MIT, as does the [upstream pyannote model](https://huggingface.co/pyannote/segmentation-3.0).

```ts
const pipeline = createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  diarization: {
    segmentationModelId: "onnx-community/pyannote-segmentation-3.0",
    revision: "733a93b6473d019a773298e08cefa686894b1854",
  },
});
```

The segmentation engine processes non-overlapping 10-second windows. Segments shorter than 0.5 seconds are discarded; adjacent equal local labels with a gap below 0.4 seconds are merged.

## NeMo TitaNet embeddings

The pipeline expects an ONNX NeMo TitaNet-large session with inputs `audio_signal [1,80,T]` and `length [1]`, and output `embs`.

The original product's LFS pointer matches this publicly available ONNX artifact:

- **Download:** [`nemo_en_titanet_large.onnx`](https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/7829dca2f727a909e19d85983779c16db91a8f98/nemo_en_titanet_large.onnx)
- **Size:** `101405493` bytes (verified with an HTTP HEAD request).
- **SHA-256:** `d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77`.
- **Underlying model:** [NVIDIA TitaNet-Large](https://huggingface.co/nvidia/speakerverification_en_titanet_large), whose model card declares **CC-BY-4.0**.
- **Model overview:** [NVIDIA NGC TitaNet-L](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_large).

Verify the exact file before using it:

```bash
curl -L -o nemo_en_titanet_large.onnx \
  https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/7829dca2f727a909e19d85983779c16db91a8f98/nemo_en_titanet_large.onnx
printf 'd51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77  nemo_en_titanet_large.onnx\n' \
  | sha256sum -c -
```

The library does not assert that the mirror's conversion or redistribution terms are identical to NVIDIA's terms. Review both upstreams and preserve required attribution when redistributing the model.

### Browser

```ts
const pipeline = createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
});
```

A string/URL is fetched with streaming download progress. An `ArrayBuffer` or `Uint8Array` can be supplied instead. The host is responsible for CORS, CORP/COEP compatibility, caching headers, and model-license compliance.

### Node

```ts
const pipeline = createNodePipeline({
  nemoModelPath: "/absolute/path/nemo_en_titanet_large.onnx",
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
});
```

`nemoModel` accepts an `ArrayBuffer` or `Uint8Array` instead of a path. Exactly one of `nemoModelPath` and `nemoModel` is required.

### Integrity, size, and timeout

`NEMO_TITANET_LARGE_SHA256`, `NEMO_TITANET_LARGE_SIZE_BYTES`, and `NEMO_TITANET_LARGE_URL` export the known artifact metadata. Set `nemoModelSha256` to verify bytes before `InferenceSession.create`; custom models need their own digest. If no digest is supplied, the library does not claim to have verified the model.

The browser downloader enforces `nemoModelMaxBytes` (default `200000000`) against both `Content-Length` and actual streamed bytes, and aborts after `nemoModelFetchTimeoutMs` (default `120000`; set `0` to disable the timeout). The same size limit is applied to Node paths/buffers and to browser buffers. `dispose()` aborts an active browser download. Increase limits only for a trusted custom artifact.

The documented download URL is pinned to repository revision `7829dca2f727a909e19d85983779c16db91a8f98`, not mutable `main`.

## Transformers.js cache and offline use

Whisper and pyannote use the standard Transformers.js cache. The library does not change `env.allowLocalModels` or other global Transformers.js settings.

Pass supported options through the engine configuration:

```ts
asr: {
  pipelineOptions: {
    local_files_only: true,
    // cache_dir: "/persistent/cache", // Node-compatible deployments
  },
},
diarization: {
  segmentationOptions: { local_files_only: true },
},
```

With `local_files_only`, models must already exist in the configured Transformers.js cache or at the supplied local model identifier. Test the exact deployment layout before disabling downloads.

NeMo is outside the Transformers.js cache: cache the fetched URL in the browser's application/HTTP cache, supply a buffer, or provide a local Node path.

## ONNX Runtime assets

No ORT WASM binary is vendored. Install the peer matching your runtime:

```bash
npm install onnxruntime-web  # browser
npm install onnxruntime-node@1.30.0 # Node, aligned with Transformers.js 4.3.2
```

By default, `onnxruntime-web` uses its own asset resolution. For self-hosting, deploy the WASM files from the **same installed ONNX Runtime version** and set:

```ts
createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  ortWasmBaseUrl: "/ort/",
});
```

`ortWasmBaseUrl` explicitly modifies ONNX Runtime Web's global `env.wasm.wasmPaths`; use one consistent value in the page/worker. The library does not monkey-patch `WebAssembly.Memory` or apply the original product's mobile workaround. If the host needs that workaround, configure it explicitly in its worker.

## Network and privacy

First use may contact Hugging Face and the configured NeMo/ORT asset origins. After all assets are cached or supplied locally, inference itself is local. The library has no telemetry and does not send audio or transcripts to ZIL.digital.
