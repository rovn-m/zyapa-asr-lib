import type { PcmAudio } from "../types.js";

function ascii(view: DataView, offset: number, length: number): string {
  let value = "";
  for (let index = 0; index < length; index++) {
    value += String.fromCharCode(view.getUint8(offset + index));
  }
  return value;
}

/** Decodes an uncompressed PCM16 RIFF/WAVE buffer and downmixes all channels to mono. */
export function decodeWavPcm16(bytes: Uint8Array): PcmAudio {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 12 || ascii(view, 0, 4) !== "RIFF" || ascii(view, 8, 4) !== "WAVE") {
    throw new Error("input is not a RIFF/WAVE file");
  }

  let channels = 0;
  let sampleRate = 0;
  let bits = 0;
  let format = 0;
  let dataOffset = -1;
  let dataLength = 0;
  let offset = 12;

  while (offset + 8 <= bytes.byteLength) {
    const id = ascii(view, offset, 4);
    const size = view.getUint32(offset + 4, true);
    if (offset + 8 + size > bytes.byteLength) {
      throw new Error("WAV chunk extends beyond the input buffer");
    }
    if (id === "fmt ") {
      if (size < 16) throw new Error("WAV fmt chunk is too short");
      format = view.getUint16(offset + 8, true);
      channels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bits = view.getUint16(offset + 22, true);
    } else if (id === "data") {
      dataOffset = offset + 8;
      dataLength = size;
    }
    offset += 8 + size + (size % 2);
  }

  if (format !== 1 || bits !== 16) {
    throw new Error("only uncompressed 16-bit PCM WAV is supported");
  }
  if (!channels || !sampleRate || dataOffset < 0) {
    throw new Error("WAV is missing a valid fmt or data chunk");
  }

  const frames = Math.floor(dataLength / (2 * channels));
  const samples = new Float32Array(frames);
  for (let frame = 0; frame < frames; frame++) {
    let sum = 0;
    for (let channel = 0; channel < channels; channel++) {
      const position = dataOffset + (frame * channels + channel) * 2;
      sum += view.getInt16(position, true) / 32_768;
    }
    samples[frame] = sum / channels;
  }
  return { samples, sampleRate };
}

export async function readWavFile(path: string): Promise<PcmAudio> {
  const { readFile } = await import("node:fs/promises");
  return decodeWavPcm16(await readFile(path));
}
