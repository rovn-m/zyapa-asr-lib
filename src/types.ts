/** Mono PCM audio. Samples are normalized floating-point values, typically in [-1, 1]. */
export interface PcmAudio {
  samples: Float32Array;
  /** Samples per second. All pipeline stages resample input to 16 kHz. */
  sampleRate: number;
}

/** Validated mono PCM at the sample rate required by Whisper and the diarization models. */
export interface PreparedAudio extends PcmAudio {
  sampleRate: 16_000;
  /** Duration in seconds. */
  duration: number;
}

/** A timestamped Whisper chunk. Times are seconds from the start of the audio. */
export interface AsrChunk {
  start: number;
  end: number;
  text: string;
  /** Overrides diarization when the speaker is already known. */
  speaker?: string;
  /** Optional host-defined channel; chunks from different channels are never merged. */
  channel?: string;
}

export interface AsrResult {
  chunks: AsrChunk[];
  text: string;
  duration: number;
  /** Requested language; automatic detection currently does not return a detected code. */
  language?: string;
}

/** A diarization interval. Overlapping intervals are preserved. */
export interface DiarSegment {
  start: number;
  end: number;
  speaker: string;
}

/**
 * Timed text emitted by Whisper. Despite the historic name, `w` contains a whole
 * ASR chunk, not an individual word, unless a custom ASR stage supplies words.
 */
export interface Word {
  t0: number;
  t1: number;
  w: string;
}

export interface Utterance {
  start: number;
  end: number;
  speaker: string;
  text: string;
  words: Word[];
  /** Optional host-defined channel preserved from the first chunk. */
  channel?: string;
}

export interface SpeakerStat {
  /** Sum of diarization interval durations in seconds; overlaps are not deduplicated. */
  totalTime: number;
  /** Number of whitespace-delimited tokens in the recognized text. */
  wordCount: number;
}

export interface TranscriptionResult {
  utterances: Utterance[];
  diarization: DiarSegment[];
  numSpeakers: number;
  duration: number;
  speakerStats: Record<string, SpeakerStat>;
}
