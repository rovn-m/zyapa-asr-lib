import type { AsrEngineConfig } from "../asr.js";
import type { DiarizationEngineConfig } from "../diarization.js";
import { Pipeline } from "../pipeline.js";
import { NodeDiarizationRuntime, type NodeDiarizationRuntimeConfig } from "./runtime.js";

export interface NodePipelineConfig extends NodeDiarizationRuntimeConfig {
  asr?: AsrEngineConfig;
  diarization?: DiarizationEngineConfig;
}

export function createNodePipeline(config: NodePipelineConfig): Pipeline {
  const runtime = new NodeDiarizationRuntime(config);
  return new Pipeline({
    asr: config.asr,
    diarization: config.diarization,
    runtime,
    detectDevice: async (preference) => {
      if (preference === "webgpu") {
        throw new Error("WebGPU is not supported by the onnxruntime-node adapter");
      }
      return "wasm";
    },
  });
}

export {
  NodeDiarizationRuntime,
  type NodeDiarizationRuntimeConfig,
  type NodeOrtModule,
} from "./runtime.js";
export { decodeWavPcm16, readWavFile } from "./wav.js";
