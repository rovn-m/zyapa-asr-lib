import { NEMO_TITANET_LARGE_SHA256 } from "@zil-digital/zyapa-asr";
import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser";

/** Run from a browser application or its bundler-managed worker. */
export async function transcribeFile(file: File) {
  const pipeline = createBrowserPipeline({
    nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
    nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
  });

  try {
    return await pipeline.process(file, {
      language: "ru",
      seed: 42,
      onProgress(event) {
        console.log(event);
      },
    });
  } finally {
    await pipeline.dispose();
  }
}
