import { TARGET_SAMPLE_RATE } from "../audio.js";
import { throwIfAborted } from "../errors.js";
import type { PreparedAudio } from "../types.js";

export interface DecodeAudioOptions {
  signal?: AbortSignal;
  audioContextFactory?: () => AudioContext;
  offlineAudioContextFactory?: (
    channels: number,
    length: number,
    sampleRate: number,
  ) => OfflineAudioContext;
}

function defaultAudioContextFactory(): AudioContext {
  const scope = globalThis as typeof globalThis & {
    webkitAudioContext?: typeof AudioContext;
  };
  const Constructor = globalThis.AudioContext ?? scope.webkitAudioContext;
  if (!Constructor) throw new Error("Web Audio API is unavailable in this runtime");
  return new Constructor();
}

function defaultOfflineAudioContextFactory(
  channels: number,
  length: number,
  sampleRate: number,
): OfflineAudioContext {
  if (!globalThis.OfflineAudioContext) {
    throw new Error("OfflineAudioContext is unavailable in this runtime");
  }
  return new OfflineAudioContext(channels, length, sampleRate);
}

/** Decodes a browser-supported encoded audio Blob/ArrayBuffer to mono 16 kHz PCM. */
export async function decodeToMono16k(
  input: Blob | ArrayBuffer,
  onProgress?: (fraction: number) => void,
  options: DecodeAudioOptions = {},
): Promise<PreparedAudio> {
  throwIfAborted(options.signal);
  onProgress?.(0.05);
  const encoded = input instanceof ArrayBuffer ? input : await input.arrayBuffer();
  throwIfAborted(options.signal);
  onProgress?.(0.25);

  const decodeContext = (options.audioContextFactory ?? defaultAudioContextFactory)();
  let decoded: AudioBuffer;
  try {
    decoded = await decodeContext.decodeAudioData(encoded.slice(0));
  } catch (error) {
    throw new Error("failed to decode audio with Web Audio API", { cause: error });
  } finally {
    try {
      await decodeContext.close();
    } catch {
      // Closing a best-effort temporary context must not mask the decoded audio.
    }
  }
  throwIfAborted(options.signal);
  onProgress?.(0.6);

  const frames = Math.max(1, Math.ceil(decoded.duration * TARGET_SAMPLE_RATE));
  const offline = (options.offlineAudioContextFactory ?? defaultOfflineAudioContextFactory)(
    1,
    frames,
    TARGET_SAMPLE_RATE,
  );
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  throwIfAborted(options.signal);
  onProgress?.(0.95);

  const channel = rendered.getChannelData(0);
  const samples = new Float32Array(channel.length);
  samples.set(channel);
  onProgress?.(1);
  return {
    samples,
    sampleRate: TARGET_SAMPLE_RATE,
    duration: rendered.duration,
  };
}
