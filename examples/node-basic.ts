import { createNodePipeline, readWavFile } from "@zil-digital/zyapa-asr/node";

async function main() {
  const [wavPath] = process.argv.slice(2);
  const nemoModelPath = process.env.ZYAPA_NEMO_MODEL;
  if (!wavPath || !nemoModelPath) {
    throw new Error(
      "Usage: ZYAPA_NEMO_MODEL=/path/nemo.onnx tsx examples/node-basic.ts meeting.wav",
    );
  }

  const pipeline = createNodePipeline({ nemoModelPath });
  try {
    const audio = await readWavFile(wavPath);
    const result = await pipeline.process(audio, {
      language: process.env.ZYAPA_LANGUAGE || "ru",
      seed: 42,
      onProgress(event) {
        console.error(JSON.stringify(event));
      },
    });
    console.log(JSON.stringify(result, null, 2));
  } finally {
    await pipeline.dispose();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
