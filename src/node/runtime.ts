import type { DiarDeps, OrtTensorConstructor, ReleasableOrtSession } from "../diarization.js";
import { throwIfAborted } from "../errors.js";
import { verifyModelIntegrity } from "../model-integrity.js";
import { DEFAULT_NEMO_MODEL_MAX_BYTES } from "../models.js";
import type { DiarizationRuntime, DiarizationRuntimeContext } from "../pipeline.js";

export interface NodeOrtModule {
  Tensor: OrtTensorConstructor;
  InferenceSession: {
    create(
      model: Uint8Array,
      options?: { graphOptimizationLevel?: "all" },
    ): Promise<ReleasableOrtSession>;
  };
}

export interface NodeDiarizationRuntimeConfig {
  nemoModelPath?: string;
  nemoModel?: ArrayBuffer | Uint8Array;
  nemoModelSha256?: string;
  nemoModelMaxBytes?: number;
  ortLoader?: () => Promise<NodeOrtModule>;
  readFile?: (path: string) => Promise<Uint8Array>;
}

const defaultOrtLoader = async (): Promise<NodeOrtModule> =>
  (await import("onnxruntime-node")) as unknown as NodeOrtModule;

/** Lazy Node ONNX Runtime adapter; neither fs nor the native module is loaded at import time. */
export class NodeDiarizationRuntime implements DiarizationRuntime {
  private readonly ortLoader: () => Promise<NodeOrtModule>;
  private readonly readFile: (path: string) => Promise<Uint8Array>;
  private depsPromise: Promise<DiarDeps> | null = null;
  private session: ReleasableOrtSession | null = null;
  private disposed = false;
  private disposePromise: Promise<void> | null = null;

  constructor(private readonly config: NodeDiarizationRuntimeConfig) {
    if (Boolean(config.nemoModelPath) === Boolean(config.nemoModel)) {
      throw new Error("provide exactly one of nemoModelPath or nemoModel");
    }
    this.ortLoader = config.ortLoader ?? defaultOrtLoader;
    this.readFile =
      config.readFile ??
      (async (path) => {
        const { readFile } = await import("node:fs/promises");
        return readFile(path);
      });
  }

  private async initialize(): Promise<DiarDeps> {
    const [ort, model] = await Promise.all([
      this.ortLoader(),
      this.config.nemoModel
        ? Promise.resolve(this.config.nemoModel)
        : this.readFile(this.config.nemoModelPath as string),
    ]);
    const bytes = model instanceof Uint8Array ? model : new Uint8Array(model);
    await verifyModelIntegrity(bytes, {
      maxBytes: this.config.nemoModelMaxBytes ?? DEFAULT_NEMO_MODEL_MAX_BYTES,
      sha256: this.config.nemoModelSha256,
    });
    const session = await ort.InferenceSession.create(bytes, {
      graphOptimizationLevel: "all",
    });
    if (this.disposed) {
      await session.release?.();
      throw new Error("node diarization runtime is disposed");
    }
    this.session = session;
    return { Tensor: ort.Tensor, nemoSession: session };
  }

  async getDeps(context: DiarizationRuntimeContext): Promise<DiarDeps> {
    if (this.disposed) throw new Error("node diarization runtime is disposed");
    if (context.device === "webgpu") {
      throw new Error("WebGPU is not supported by the onnxruntime-node adapter");
    }
    throwIfAborted(context.signal);
    if (!this.depsPromise) {
      const pending = this.initialize();
      this.depsPromise = pending;
      void pending.catch(() => {
        if (this.depsPromise === pending) this.depsPromise = null;
      });
    }
    const deps = await this.depsPromise;
    throwIfAborted(context.signal);
    return deps;
  }

  async dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    this.disposed = true;
    this.disposePromise = (async () => {
      const pending = this.depsPromise;
      if (pending) await pending.catch(() => undefined);
      this.depsPromise = null;
      await this.session?.release?.();
      this.session = null;
    })();
    return this.disposePromise;
  }
}
