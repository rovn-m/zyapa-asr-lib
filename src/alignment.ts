import type {
  AsrChunk,
  DiarSegment,
  SpeakerStat,
  TranscriptionResult,
  Utterance,
} from "./types.js";

function overlap(a0: number, a1: number, b0: number, b1: number): number {
  return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
}

/** Returns the speaker with maximum total overlap, or the nearest speaker if none overlaps. */
export function assignSpeaker(
  chunk: { start: number; end: number },
  diarization: DiarSegment[],
): string | null {
  if (diarization.length === 0) return null;

  const totals = new Map<string, number>();
  for (const segment of diarization) {
    const value = overlap(chunk.start, chunk.end, segment.start, segment.end);
    if (value > 0) {
      totals.set(segment.speaker, (totals.get(segment.speaker) ?? 0) + value);
    }
  }

  if (totals.size > 0) {
    let bestSpeaker: string | null = null;
    let bestOverlap = -1;
    for (const [speaker, value] of totals) {
      if (value > bestOverlap) {
        bestOverlap = value;
        bestSpeaker = speaker;
      }
    }
    return bestSpeaker;
  }

  const middle = (chunk.start + chunk.end) / 2;
  let bestSpeaker: string | null = null;
  let bestDistance = Infinity;
  for (const segment of diarization) {
    const distance =
      segment.end < middle
        ? middle - segment.end
        : segment.start > middle
          ? segment.start - middle
          : 0;
    if (distance < bestDistance) {
      bestDistance = distance;
      bestSpeaker = segment.speaker;
    }
  }
  return bestSpeaker;
}

function wordCount(text: string): number {
  return text.split(/\s+/).filter(Boolean).length;
}

/**
 * Assigns speakers to chronological ASR chunks and merges adjacent chunks from the
 * same speaker when their gap is at most `gap` seconds.
 */
export function mergeAsrDiar(chunks: AsrChunk[], diarization: DiarSegment[], gap = 1): Utterance[] {
  const utterances: Utterance[] = [];

  for (const chunk of chunks) {
    const speaker = chunk.speaker ?? assignSpeaker(chunk, diarization) ?? "SPEAKER_00";
    const last = utterances.at(-1);
    if (
      last &&
      last.speaker === speaker &&
      last.channel === chunk.channel &&
      chunk.start - last.end <= gap
    ) {
      last.end = Math.max(last.end, chunk.end);
      last.text = `${last.text} ${chunk.text}`.trim();
      last.words.push({ t0: chunk.start, t1: chunk.end, w: chunk.text });
    } else {
      utterances.push({
        start: chunk.start,
        end: chunk.end,
        speaker,
        text: chunk.text,
        words: [{ t0: chunk.start, t1: chunk.end, w: chunk.text }],
        ...(chunk.channel !== undefined ? { channel: chunk.channel } : {}),
      });
    }
  }

  return utterances;
}

/**
 * Builds the complete result, normalizes speaker labels by first appearance, and
 * calculates per-speaker statistics. Input arrays are not mutated.
 */
export function buildResult(
  chunks: AsrChunk[],
  diarization: DiarSegment[],
  duration: number,
  gap = 1,
  fixedSpeakers: ReadonlySet<string> = new Set(),
): TranscriptionResult {
  const merged = mergeAsrDiar(chunks, diarization, gap);

  const rename = new Map<string, string>();
  const reservedLabels = new Set(fixedSpeakers);
  let index = 0;
  const nextLabel = () => {
    let candidate: string;
    do {
      candidate = `SPEAKER_${String(index++).padStart(2, "0")}`;
    } while (reservedLabels.has(candidate));
    reservedLabels.add(candidate);
    return candidate;
  };
  const register = (speaker: string) => {
    if (!rename.has(speaker)) {
      rename.set(speaker, fixedSpeakers.has(speaker) ? speaker : nextLabel());
    }
  };
  for (const utterance of merged) register(utterance.speaker);
  for (const segment of diarization) register(segment.speaker);

  const utterances = merged.map((utterance) => ({
    ...utterance,
    speaker: rename.get(utterance.speaker) ?? utterance.speaker,
  }));
  const normalizedDiarization = diarization.map((segment) => ({
    ...segment,
    speaker: rename.get(segment.speaker) ?? segment.speaker,
  }));

  const speakerStats: Record<string, SpeakerStat> = {};
  const ensure = (speaker: string): SpeakerStat =>
    (speakerStats[speaker] ??= { totalTime: 0, wordCount: 0 });
  for (const segment of normalizedDiarization) {
    ensure(segment.speaker).totalTime += segment.end - segment.start;
  }
  for (const utterance of utterances) {
    ensure(utterance.speaker).wordCount += wordCount(utterance.text);
  }

  return {
    utterances,
    diarization: normalizedDiarization,
    numSpeakers: Object.keys(speakerStats).length,
    duration,
    speakerStats,
  };
}

/** Descriptive alias for buildResult. */
export const alignTranscription = buildResult;
