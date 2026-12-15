import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { build } from "esbuild";
import { mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const temporary = mkdtempSync(join(root, ".tmp-package-"));
const npm = process.platform === "win32" ? "npm.cmd" : "npm";

function run(command, args, cwd) {
  return execFileSync(command, args, {
    cwd,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    maxBuffer: 20 * 1024 * 1024,
  });
}

try {
  const packOutput = run(
    npm,
    ["pack", "--json", "--ignore-scripts", "--pack-destination", temporary],
    root,
  );
  const [pack] = JSON.parse(packOutput);
  assert.ok(pack?.filename, "npm pack returned no tarball");
  const paths = pack.files.map((file) => file.path);
  for (const required of [
    "dist/index.js",
    "dist/index.d.ts",
    "dist/browser/index.js",
    "dist/node/index.js",
    "README.md",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "docs/models.md",
    "examples/browser-worker.ts",
    "CHANGELOG.md",
  ]) {
    assert.ok(paths.includes(required), `tarball is missing ${required}`);
  }
  const rootFiles = new Set([
    "package.json",
    "README.md",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
  ]);
  for (const path of paths) {
    const allowed =
      rootFiles.has(path) ||
      /^dist\/(?:browser\/|node\/)?[a-z-]+\.(?:js|js\.map|d\.ts|d\.ts\.map)$/.test(path) ||
      /^docs\/[A-Za-z0-9._/-]+\.md$/.test(path) ||
      /^examples\/[a-z-]+\.ts$/.test(path);
    assert.ok(allowed, `unexpected file in tarball: ${path}`);
  }
  assert.equal(
    paths.some((path) => /(^|\/)(test|tests|src|node_modules|\.git)(\/|$)/.test(path)),
    false,
  );

  const tarball = join(temporary, pack.filename);
  const consumer = join(temporary, "consumer");
  mkdirSync(consumer);
  writeFileSync(join(consumer, "package.json"), JSON.stringify({ private: true, type: "module" }), {
    flag: "wx",
  });
  run(
    npm,
    [
      "install",
      "--ignore-scripts",
      "--legacy-peer-deps",
      "--omit=optional",
      "--no-audit",
      "--no-fund",
      tarball,
    ],
    consumer,
  );

  const smoke = `
    import assert from "node:assert/strict";
    const core = await import("@zil-digital/zyapa-asr");
    const browser = await import("@zil-digital/zyapa-asr/browser");
    const node = await import("@zil-digital/zyapa-asr/node");

    const prepared = core.prepareAudio({ samples: new Float32Array([0, 1, 0]), sampleRate: 8000 });
    assert.equal(prepared.sampleRate, 16000);
    assert.equal(prepared.samples.length, 6);

    const pipeline = new core.Pipeline({
      asrStage: {
        transcribe: async () => ({
          chunks: [{ start: 0, end: 0.001, text: "packed" }],
          text: "packed",
          duration: 0.001,
        }),
        dispose: async () => {},
      },
      diarizationStage: {
        diarize: async () => [{ start: 0, end: 0.001, speaker: "A" }],
        dispose: async () => {},
      },
    });
    const result = await pipeline.process({ samples: new Float32Array(16), sampleRate: 16000 });
    assert.equal(result.utterances[0].text, "packed");
    assert.equal(result.utterances[0].speaker, "SPEAKER_00");
    await pipeline.dispose();

    const browserPipeline = browser.createBrowserPipeline({ nemoModelUrl: new Uint8Array([1]) });
    await browserPipeline.dispose();
    const nodePipeline = node.createNodePipeline({ nemoModel: new Uint8Array([1]) });
    await nodePipeline.dispose();

    const wav = new ArrayBuffer(46);
    const view = new DataView(wav);
    const text = (offset, value) => [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
    text(0, "RIFF"); view.setUint32(4, 38, true); text(8, "WAVEfmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    text(36, "data"); view.setUint32(40, 2, true); view.setInt16(44, 16384, true);
    const decoded = node.decodeWavPcm16(new Uint8Array(wav));
    assert.equal(decoded.samples[0], 0.5);
    console.log("packed imports and synthetic pipeline passed");
  `;
  writeFileSync(join(consumer, "smoke.mjs"), smoke);
  const output = run(process.execPath, [join(consumer, "smoke.mjs")], consumer);
  assert.match(output, /packed imports and synthetic pipeline passed/);

  writeFileSync(
    join(consumer, "browser-entry.mjs"),
    'import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser"; console.log(typeof createBrowserPipeline);',
  );
  await build({
    entryPoints: [join(consumer, "browser-entry.mjs")],
    outfile: join(consumer, "browser-bundle.mjs"),
    bundle: true,
    platform: "browser",
    format: "esm",
    external: ["@huggingface/transformers", "onnxruntime-web", "onnxruntime-web/*"],
    logLevel: "silent",
  });

  console.log(
    JSON.stringify({
      ok: true,
      tarball: pack.filename,
      files: paths.length,
      bytes: statSync(tarball).size,
      consumer: output.trim(),
      browserBundle: "passed",
    }),
  );
} finally {
  rmSync(temporary, { recursive: true, force: true });
}
