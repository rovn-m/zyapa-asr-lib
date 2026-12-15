# Contributing

## Setup

Requirements: Node.js `^18.17.0`, `^20.3.0`, or `>=21.0.0` for development (CI additionally covers 18.17.0, 20, and 22) and Git.

```bash
npm ci
npm audit --audit-level=high
npm run lint
npm run typecheck
npm test
npm run build
npm run test:package
```

The fast suite uses generated PCM and injected model doubles. It does not download models or require private fixtures.

## Development rules

- Keep the root entry runtime-neutral. Browser globals belong in `src/browser`; filesystem and native Node imports belong in `src/node` and must remain lazy.
- Do not add module-global model sessions, hidden Transformers.js environment changes, or root-relative model paths.
- Add a failing behavioral test before changing behavior, then implement and refactor. Preserve numerical behavior unless the change is intentional and documented.
- Keep real recordings and transcripts out of commits unless redistribution and privacy rights are explicitly documented.
- Do not report new DER/WER figures without the fixture provenance, model revisions, runtime versions, seed, and raw output.
- Run Prettier before submitting: `npm run format`.

## Quality tests

The optional real-model runner is documented in [docs/quality.md](docs/quality.md). It requires authorized local WAV/JSON fixtures and a real NeMo ONNX model. Ordinary CI does not run it.

Before browser-related changes, additionally test the intended bundler, WebGPU/WASM paths, worker integration, self-hosted assets, and memory profile on target devices.

## Commits and pull requests

Use focused commits with a concise conventional prefix (`feat:`, `fix:`, `docs:`, `test:`, `chore:`). Explain behavioral and numerical changes in the PR description. CI must pass lint, typecheck, tests, build, and the packed-artifact consumer smoke test.

## Release checklist

1. Update `CHANGELOG.md` and the package version.
2. Run all fast checks from a clean checkout.
3. Run the authorized real-model quality suite when algorithms or model defaults changed.
4. Inspect `npm pack --dry-run --json` for unintended files.
5. Create and push a semantic version tag such as `v0.1.0`.
6. Create a GitHub release with the built tarball when desired.
7. For the later npm release, publish `@zil-digital/zyapa-asr` with public access and install that exact version in a clean consumer.
8. Verify the remote tag/commit, repository documentation, and release assets after publication.

Security-sensitive reports should follow [SECURITY.md](SECURITY.md), not a public issue.
