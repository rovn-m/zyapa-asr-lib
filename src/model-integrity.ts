export interface ModelIntegrityOptions {
  maxBytes: number;
  sha256?: string;
}

function assertOptions(options: ModelIntegrityOptions): void {
  if (!Number.isSafeInteger(options.maxBytes) || options.maxBytes <= 0) {
    throw new Error("nemoModelMaxBytes must be a positive safe integer");
  }
  if (options.sha256 && !/^[a-fA-F0-9]{64}$/.test(options.sha256)) {
    throw new Error("nemoModelSha256 must be a 64-character hexadecimal SHA-256 digest");
  }
}

/** Enforces a model size limit and optionally verifies its SHA-256 before ONNX creation. */
export async function verifyModelIntegrity(
  model: ArrayBuffer | Uint8Array,
  options: ModelIntegrityOptions,
): Promise<void> {
  assertOptions(options);
  const bytes = model instanceof Uint8Array ? model : new Uint8Array(model);
  if (bytes.byteLength > options.maxBytes) {
    throw new Error(`NeMo model size ${bytes.byteLength} exceeds limit ${options.maxBytes}`);
  }
  if (!options.sha256) return;
  if (!globalThis.crypto?.subtle) {
    throw new Error("Web Crypto SHA-256 is unavailable in this runtime");
  }
  const input = new Uint8Array(bytes.byteLength);
  input.set(bytes);
  const digest = await globalThis.crypto.subtle.digest("SHA-256", input);
  const actual = Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
  if (actual !== options.sha256.toLowerCase()) {
    throw new Error(`NeMo model SHA-256 mismatch: expected ${options.sha256}, got ${actual}`);
  }
}
