import { readFile } from "node:fs/promises";

import { createNodePipeline, readWavFile } from "../src/node/index.js";
import type { TranscriptionResult } from "../src/types.js";
import type { AsrModelSize, SegQuality } from "../src/options.js";
import { MODEL_REVISIONS } from "../src/asr.js";
import { DEFAULT_SEGMENTATION_REVISION } from "../src/diarization.js";
import { NEMO_TITANET_LARGE_SHA256 } from "../src/models.js";
import type { MetricSegment } from "./metrics.js";
import { computeDER } from "./metrics.js";
import { wer } from "./wer.js";

interface GoldSegment extends MetricSegment {
  text: string;
}

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is required`);
  return value;
}

function optionalNumber(name: string): number | undefined {
  const value = process.env[name];
  if (value == null || value === "") return undefined;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error(`${name} must be a finite number`);
  return parsed;
}

function optionalInteger(name: string): number | undefined {
  const value = optionalNumber(name);
  if (value != null && (!Number.isInteger(value) || value < 0)) {
    throw new Error(`${name} must be a non-negative integer`);
  }
  return value;
}

async function dependencyVersion(name: string): Promise<string> {
  const manifest = JSON.parse(
    await readFile(new URL(`../node_modules/${name}/package.json`, import.meta.url), "utf8"),
  ) as { version: string };
  return manifest.version;
}

async function main() {
  const wavPath = required("ZYAPA_QUALITY_WAV");
  const goldPath = required("ZYAPA_QUALITY_GOLD");
  const nemoModelPath = required("ZYAPA_NEMO_MODEL");
  const model = (process.env.ZYAPA_QUALITY_MODEL ?? "large-v3-turbo") as AsrModelSize;
  const segQuality = (process.env.ZYAPA_QUALITY_SEG_QUALITY ?? "auto") as SegQuality;
  const language =
    process.env.ZYAPA_QUALITY_LANGUAGE === "" ? null : (process.env.ZYAPA_QUALITY_LANGUAGE ?? "ru");
  const limitSeconds = optionalNumber("ZYAPA_QUALITY_LIMIT_SECONDS") ?? null;
  const numSpeakers = optionalInteger("ZYAPA_QUALITY_NUM_SPEAKERS") ?? null;
  if (numSpeakers === 0) throw new Error("ZYAPA_QUALITY_NUM_SPEAKERS must be positive");
  const seed = optionalInteger("ZYAPA_QUALITY_SEED") ?? 42;
  const asrRevision = process.env.ZYAPA_QUALITY_ASR_REVISION ?? MODEL_REVISIONS[model];
  const segmentationRevision =
    process.env.ZYAPA_QUALITY_SEGMENTATION_REVISION ?? DEFAULT_SEGMENTATION_REVISION;
  const nemoSha256 = process.env.ZYAPA_NEMO_SHA256 ?? NEMO_TITANET_LARGE_SHA256;

  const parsed = JSON.parse(await readFile(goldPath, "utf8")) as {
    segments?: GoldSegment[];
  };
  if (!Array.isArray(parsed.segments)) throw new Error("gold JSON must contain segments[]");

  const [audio, pipeline] = await Promise.all([
    readWavFile(wavPath),
    Promise.resolve(
      createNodePipeline({
        nemoModelPath,
        nemoModelSha256: nemoSha256,
        asr: { revision: asrRevision },
        diarization: { revision: segmentationRevision },
      }),
    ),
  ]);
  let result: TranscriptionResult;
  try {
    result = await pipeline.process(audio, {
      language,
      asrModel: model,
      numSpeakers,
      seed,
      segQuality,
      limitSeconds,
      ...(process.env.ZYAPA_QUALITY_PROGRESS === "1"
        ? { onProgress: (event: unknown) => console.error(JSON.stringify(event)) }
        : {}),
    });
  } finally {
    await pipeline.dispose();
  }

  const reference = parsed.segments
    .filter((segment) => segment.start < result.duration)
    .map((segment) => ({ ...segment, end: Math.min(segment.end, result.duration) }));
  const der = computeDER(reference, result.diarization, { collar: 0.25 });
  const hypothesisText = result.utterances.map((utterance) => utterance.text).join(" ");
  const referenceText = reference.map((segment) => segment.text).join(" ");
  const wordError = wer(referenceText, hypothesisText);
  const output = {
    duration: result.duration,
    referenceSpeakers: new Set(reference.map((segment) => segment.speaker)).size,
    predictedSpeakers: result.numSpeakers,
    der,
    wer: wordError,
    settings: { model, language, numSpeakers, seed, segQuality, limitSeconds },
    revisions: {
      asr: asrRevision,
      segmentation: segmentationRevision,
      nemoSha256,
      transformers: await dependencyVersion("@huggingface/transformers"),
      onnxruntimeNode: await dependencyVersion("onnxruntime-node"),
    },
    fixture: { wavPath, goldPath, nemoModelPath },
  } satisfies Record<string, unknown>;
  console.log(JSON.stringify(output, null, 2));

  const derMax = optionalNumber("ZYAPA_QUALITY_DER_MAX");
  const werMax = optionalNumber("ZYAPA_QUALITY_WER_MAX");
  if (derMax != null && der.der > derMax) {
    throw new Error(`DER ${der.der} exceeds ${derMax}`);
  }
  if (werMax != null && wordError.wer > werMax) {
    throw new Error(`WER ${wordError.wer} exceeds ${werMax}`);
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
