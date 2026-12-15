# Security policy

## Supported versions

Security fixes are applied to the latest `main` revision and the newest release tag. Version `0.1.x` is the initial extraction series; no older release lines are currently maintained.

## Reporting a vulnerability

Use GitHub's private **Report a vulnerability** flow for `rovn-m/zyapa-asr-lib` when it is available. Otherwise contact the maintainers through their listed GitHub profiles. Do not include credentials, private recordings, customer transcripts, or exploit-sensitive production details in a public issue.

Include the affected commit/version, runtime, reproduction steps, impact, and a minimal synthetic example where possible.

## Data and model handling

The library has no telemetry and does not upload audio or transcripts. Model downloads, Hugging Face cache behavior, NeMo/ORT asset hosting, and any decoder chosen by the host application have separate security and privacy properties.

Consumers are responsible for:

- validating downloaded model checksums and trusting model sources;
- serving WASM and ONNX assets with appropriate CORS/CORP/COEP headers;
- protecting local model caches and transcripts;
- reviewing third-party model licenses and privacy terms;
- keeping ONNX Runtime, Transformers.js, Node.js, and browser dependencies updated.
