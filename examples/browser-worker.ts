import { NEMO_TITANET_LARGE_SHA256 } from "@zil-digital/zyapa-asr";
import { createBrowserPipeline } from "@zil-digital/zyapa-asr/browser";
import type {
  PipelineProgressEvent,
  ProcessOptions,
  TranscriptionResult,
} from "@zil-digital/zyapa-asr";

interface ProcessMessage {
  type: "process";
  audio: { samples: Float32Array; sampleRate: number };
  options?: Partial<ProcessOptions>;
}

interface DisposeMessage {
  type: "dispose";
}

type WorkerRequest = ProcessMessage | DisposeMessage;
type WorkerResponse =
  | { type: "progress"; event: PipelineProgressEvent }
  | { type: "partial"; chunks: { start: number; end: number; text: string }[] }
  | { type: "result"; result: TranscriptionResult }
  | { type: "disposed" }
  | { type: "error"; message: string };

const workerScope = self as unknown as {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(message: WorkerResponse): void;
};

const pipeline = createBrowserPipeline({
  nemoModelUrl: "/models/nemo_en_titanet_large.onnx",
  nemoModelSha256: NEMO_TITANET_LARGE_SHA256,
  // Must point to WASM assets from the installed onnxruntime-web version.
  // ortWasmBaseUrl: "/ort/",
});

workerScope.onmessage = async ({ data }) => {
  try {
    if (data.type === "dispose") {
      await pipeline.dispose();
      workerScope.postMessage({ type: "disposed" });
      return;
    }

    const result = await pipeline.process(data.audio, {
      ...data.options,
      onProgress: (event) => workerScope.postMessage({ type: "progress", event }),
      onPartialResult: (chunks) => workerScope.postMessage({ type: "partial", chunks }),
    });
    workerScope.postMessage({ type: "result", result });
  } catch (error) {
    workerScope.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
