import type { ProgressInfo } from "../asr.js";
import type { DiarDeps, OrtTensorConstructor, ReleasableOrtSession } from "../diarization.js";
import { throwIfAborted } from "../errors.js";
import type { Device } from "../options.js";
import type { DiarizationRuntime, DiarizationRuntimeContext } from "../pipeline.js";

export interface BrowserOrtModule {
  Tensor: OrtTensorConstructor;
  InferenceSession: {
    create(
      model: ArrayBuffer | Uint8Array,
      options: {
        executionProviders: string[];
        graphOptimizationLevel: "all";
      },
    ): Promise<ReleasableOrtSession>;
  };
  env?: { wasm: { wasmPaths?: unknown } };
}

export type BrowserModelSource = string | URL | ArrayBuffer | Uint8Array;

export interface BrowserDiarizationRuntimeConfig {
  nemoModelUrl: BrowserModelSource;
  /** Explicit global ONNX Runtime Web WASM setting; omit to keep the runtime default. */
  ortWasmBaseUrl?: string | URL;
  fetcher?: typeof fetch;
  ortLoader?: () => Promise<BrowserOrtModule>;
}

const defaultOrtLoader = async (): Promise<BrowserOrtModule> =>
  (await import("onnxruntime-web/webgpu")) as unknown as BrowserOrtModule;

function copyArrayBuffer(source: ArrayBuffer | Uint8Array): ArrayBuffer {
  if (source instanceof ArrayBuffer) return source.slice(0);
  const copy = new Uint8Array(source.byteLength);
  copy.set(source);
  return copy.buffer;
}

/** Lazy browser ONNX Runtime Web runtime for the external NeMo model asset. */
export class BrowserDiarizationRuntime implements DiarizationRuntime {
  private readonly ortLoader: () => Promise<BrowserOrtModule>;
  private ortPromise: Promise<BrowserOrtModule> | null = null;
  private modelPromise: Promise<ArrayBuffer> | null = null;
  private cached: {
    device: Device;
    deps: DiarDeps;
    session: ReleasableOrtSession;
  } | null = null;
  private disposed = false;

  constructor(private readonly config: BrowserDiarizationRuntimeConfig) {
    this.ortLoader = config.ortLoader ?? defaultOrtLoader;
  }

  private getOrt(): Promise<BrowserOrtModule> {
    if (!this.ortPromise) {
      const pending = this.ortLoader().then((ort) => {
        if (this.config.ortWasmBaseUrl && ort.env) {
          ort.env.wasm.wasmPaths = String(this.config.ortWasmBaseUrl);
        }
        return ort;
      });
      this.ortPromise = pending;
      void pending.catch(() => {
        if (this.ortPromise === pending) this.ortPromise = null;
      });
    }
    return this.ortPromise;
  }

  private getModel(
    signal?: AbortSignal,
    onProgress?: (progress: ProgressInfo) => void,
  ): Promise<ArrayBuffer> {
    if (!this.modelPromise) {
      const pending = this.fetchModel(signal, onProgress);
      this.modelPromise = pending;
      void pending.catch(() => {
        if (this.modelPromise === pending) this.modelPromise = null;
      });
    }
    return this.modelPromise;
  }

  private async fetchModel(
    signal?: AbortSignal,
    onProgress?: (progress: ProgressInfo) => void,
  ): Promise<ArrayBuffer> {
    const source = this.config.nemoModelUrl;
    if (typeof source !== "string" && !(source instanceof URL)) {
      return copyArrayBuffer(source);
    }
    const url = String(source);
    const fetcher = this.config.fetcher ?? globalThis.fetch?.bind(globalThis);
    if (!fetcher) throw new Error("fetch is unavailable; provide nemoModelUrl as a buffer");
    const response = await fetcher(url, { signal });
    if (!response.ok) {
      throw new Error(`failed to download NeMo model: HTTP ${response.status}`);
    }
    const total = Number(response.headers.get("content-length") ?? 0);
    if (!response.body || !total) {
      const buffer = await response.arrayBuffer();
      onProgress?.({
        status: "done",
        file: url,
        loaded: buffer.byteLength,
        total: buffer.byteLength,
        progress: 1,
      });
      return buffer;
    }

    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      throwIfAborted(signal);
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      onProgress?.({ status: "progress", file: url, loaded, total, progress: loaded / total });
    }
    const output = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      output.set(chunk, offset);
      offset += chunk.length;
    }
    onProgress?.({ status: "done", file: url, loaded, total, progress: 1 });
    return output.buffer;
  }

  async getDeps(context: DiarizationRuntimeContext): Promise<DiarDeps> {
    if (this.disposed) throw new Error("browser diarization runtime is disposed");
    throwIfAborted(context.signal);
    if (this.cached?.device === context.device) return this.cached.deps;
    if (this.cached) {
      await this.cached.session.release?.();
      this.cached = null;
    }

    const [ort, model] = await Promise.all([
      this.getOrt(),
      this.getModel(context.signal, context.onProgress),
    ]);
    throwIfAborted(context.signal);
    const session = await ort.InferenceSession.create(model, {
      executionProviders: context.device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: "all",
    });
    if (context.signal?.aborted) {
      await session.release?.();
      throwIfAborted(context.signal);
    }
    const deps = { Tensor: ort.Tensor, nemoSession: session };
    this.cached = { device: context.device, deps, session };
    return deps;
  }

  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    const session = this.cached?.session;
    this.cached = null;
    this.modelPromise = null;
    await session?.release?.();
  }
}
