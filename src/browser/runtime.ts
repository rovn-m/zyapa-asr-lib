import type { ProgressInfo } from "../asr.js";
import type { DiarDeps, OrtTensorConstructor, ReleasableOrtSession } from "../diarization.js";
import { throwIfAborted } from "../errors.js";
import type { Device } from "../options.js";
import { verifyModelIntegrity } from "../model-integrity.js";
import { DEFAULT_NEMO_FETCH_TIMEOUT_MS, DEFAULT_NEMO_MODEL_MAX_BYTES } from "../models.js";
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
  nemoModelSha256?: string;
  nemoModelMaxBytes?: number;
  nemoModelFetchTimeoutMs?: number;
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
  private initialization: { device: Device; promise: Promise<DiarDeps> } | null = null;
  private disposed = false;
  private disposePromise: Promise<void> | null = null;
  private readonly lifetimeController = new AbortController();

  constructor(private readonly config: BrowserDiarizationRuntimeConfig) {
    this.ortLoader = config.ortLoader ?? defaultOrtLoader;
    const maxBytes = config.nemoModelMaxBytes ?? DEFAULT_NEMO_MODEL_MAX_BYTES;
    const timeout = config.nemoModelFetchTimeoutMs ?? DEFAULT_NEMO_FETCH_TIMEOUT_MS;
    if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0) {
      throw new Error("nemoModelMaxBytes must be a positive safe integer");
    }
    if (!Number.isFinite(timeout) || timeout < 0) {
      throw new Error("nemoModelFetchTimeoutMs must be non-negative");
    }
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
    const integrity = {
      maxBytes: this.config.nemoModelMaxBytes ?? DEFAULT_NEMO_MODEL_MAX_BYTES,
      sha256: this.config.nemoModelSha256,
    };
    if (typeof source !== "string" && !(source instanceof URL)) {
      const model = copyArrayBuffer(source);
      await verifyModelIntegrity(model, integrity);
      return model;
    }

    const url = String(source);
    const fetcher = this.config.fetcher ?? globalThis.fetch?.bind(globalThis);
    if (!fetcher) throw new Error("fetch is unavailable; provide nemoModelUrl as a buffer");
    const controller = new AbortController();
    const forwardAbort = (event: Event) => {
      const target = event.target as AbortSignal;
      controller.abort(target.reason);
    };
    signal?.addEventListener("abort", forwardAbort, { once: true });
    this.lifetimeController.signal.addEventListener("abort", forwardAbort, { once: true });
    if (signal?.aborted) controller.abort(signal.reason);
    if (this.lifetimeController.signal.aborted) {
      controller.abort(this.lifetimeController.signal.reason);
    }
    const timeoutMs = this.config.nemoModelFetchTimeoutMs ?? DEFAULT_NEMO_FETCH_TIMEOUT_MS;
    const timeout =
      timeoutMs > 0
        ? setTimeout(() => controller.abort(new Error("NeMo model download timed out")), timeoutMs)
        : null;

    try {
      const response = await fetcher(url, { signal: controller.signal });
      if (!response.ok) {
        throw new Error(`failed to download NeMo model: HTTP ${response.status}`);
      }
      const total = Number(response.headers.get("content-length") ?? 0);
      if (total > integrity.maxBytes) {
        throw new Error(`NeMo model size ${total} exceeds limit ${integrity.maxBytes}`);
      }
      if (!response.body) {
        if (!total) {
          throw new Error("cannot enforce NeMo model size without Content-Length or a stream");
        }
        const model = await response.arrayBuffer();
        await verifyModelIntegrity(model, integrity);
        onProgress?.({
          status: "done",
          file: url,
          loaded: model.byteLength,
          total: model.byteLength,
          progress: 1,
        });
        return model;
      }

      const reader = response.body.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      for (;;) {
        throwIfAborted(controller.signal);
        const { done, value } = await reader.read();
        if (done) break;
        loaded += value.length;
        if (loaded > integrity.maxBytes) {
          await reader.cancel();
          throw new Error(`NeMo model size exceeds limit ${integrity.maxBytes}`);
        }
        chunks.push(value);
        onProgress?.({
          status: "progress",
          file: url,
          loaded,
          ...(total ? { total, progress: loaded / total } : {}),
        });
      }
      const output = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) {
        output.set(chunk, offset);
        offset += chunk.length;
      }
      await verifyModelIntegrity(output, integrity);
      onProgress?.({
        status: "done",
        file: url,
        loaded,
        total: loaded,
        progress: 1,
      });
      return output.buffer;
    } finally {
      if (timeout) clearTimeout(timeout);
      signal?.removeEventListener("abort", forwardAbort);
      this.lifetimeController.signal.removeEventListener("abort", forwardAbort);
    }
  }

  private async initialize(context: DiarizationRuntimeContext): Promise<DiarDeps> {
    if (this.cached) {
      const previous = this.cached;
      this.cached = null;
      await previous.session.release?.();
    }
    if (this.disposed) throw new Error("browser diarization runtime is disposed");

    const [ort, model] = await Promise.all([
      this.getOrt(),
      this.getModel(context.signal, context.onProgress),
    ]);
    if (this.disposed) throw new Error("browser diarization runtime is disposed");
    throwIfAborted(context.signal);
    const session = await ort.InferenceSession.create(model, {
      executionProviders: context.device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: "all",
    });
    if (this.disposed || context.signal?.aborted) {
      await session.release?.();
      if (this.disposed) throw new Error("browser diarization runtime is disposed");
      throwIfAborted(context.signal);
    }
    const deps = { Tensor: ort.Tensor, nemoSession: session };
    this.cached = { device: context.device, deps, session };
    return deps;
  }

  async getDeps(context: DiarizationRuntimeContext): Promise<DiarDeps> {
    if (this.disposed) throw new Error("browser diarization runtime is disposed");
    throwIfAborted(context.signal);
    if (this.cached?.device === context.device) return this.cached.deps;
    if (this.initialization) {
      if (this.initialization.device !== context.device) {
        throw new Error("another diarization runtime initialization is already in progress");
      }
      const deps = await this.initialization.promise;
      throwIfAborted(context.signal);
      return deps;
    }

    const pending = this.initialize(context);
    this.initialization = { device: context.device, promise: pending };
    try {
      return await pending;
    } finally {
      if (this.initialization?.promise === pending) this.initialization = null;
    }
  }

  async dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    this.disposed = true;
    this.lifetimeController.abort();
    this.disposePromise = (async () => {
      const pending = this.initialization?.promise;
      if (pending) await pending.catch(() => undefined);
      const session = this.cached?.session;
      this.cached = null;
      this.modelPromise = null;
      await session?.release?.();
    })();
    return this.disposePromise;
  }
}
