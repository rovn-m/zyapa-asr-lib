export interface MetricSegment {
  start: number;
  end: number;
  speaker: string;
}

export interface DERResult {
  der: number;
  missed: number;
  falseAlarm: number;
  confusion: number;
  totalSpeech: number;
  mapping: Record<string, string>;
}

function speakers(segments: MetricSegment[]): string[] {
  return [...new Set(segments.map((segment) => segment.speaker))].sort();
}

function duration(...lists: MetricSegment[][]): number {
  let result = 0;
  for (const segments of lists) {
    for (const segment of segments) result = Math.max(result, segment.end);
  }
  return result;
}

function frameSets(segments: MetricSegment[], count: number, frame: number): Set<string>[] {
  const frames = Array.from({ length: count }, () => new Set<string>());
  for (const segment of segments) {
    const start = Math.max(0, Math.floor(segment.start / frame));
    const end = Math.min(count, Math.ceil(segment.end / frame));
    for (let index = start; index < end; index++) frames[index].add(segment.speaker);
  }
  return frames;
}

function scoredMask(reference: MetricSegment[], count: number, frame: number, collar: number) {
  const scored = new Array<boolean>(count).fill(true);
  if (collar <= 0) return scored;
  const width = Math.round(collar / frame);
  const exclude = (time: number) => {
    const center = Math.round(time / frame);
    for (let index = center - width; index <= center + width; index++) {
      if (index >= 0 && index < count) scored[index] = false;
    }
  };
  for (const segment of reference) {
    exclude(segment.start);
    exclude(segment.end);
  }
  return scored;
}

function permutations<T>(values: T[]): T[][] {
  if (values.length <= 1) return [values];
  const result: T[][] = [];
  values.forEach((value, index) => {
    const rest = [...values.slice(0, index), ...values.slice(index + 1)];
    for (const permutation of permutations(rest)) result.push([value, ...permutation]);
  });
  return result;
}

export function optimalMapping(
  reference: MetricSegment[],
  hypothesis: MetricSegment[],
  frame = 0.01,
): Record<string, string> {
  const count = Math.ceil(duration(reference, hypothesis) / frame);
  const refFrames = frameSets(reference, count, frame);
  const hypFrames = frameSets(hypothesis, count, frame);
  const refSpeakers = speakers(reference);
  const hypSpeakers = speakers(hypothesis);
  const [small, big] =
    hypSpeakers.length <= refSpeakers.length
      ? [hypSpeakers, refSpeakers]
      : [refSpeakers, hypSpeakers];
  const hypIsSmall = hypSpeakers.length <= refSpeakers.length;

  let bestMapping: Record<string, string> = {};
  let bestScore = -1;
  for (const permutation of permutations(big)) {
    const mapping: Record<string, string> = {};
    small.forEach((speaker, index) => {
      const mapped = permutation[index];
      mapping[hypIsSmall ? speaker : mapped] = hypIsSmall ? mapped : speaker;
    });
    let score = 0;
    for (let index = 0; index < count; index++) {
      for (const speaker of hypFrames[index]) {
        if (mapping[speaker] && refFrames[index].has(mapping[speaker])) score++;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestMapping = mapping;
    }
  }
  return bestMapping;
}

/** Lightweight frame-based DER with optimal label mapping and reference-boundary collar. */
export function computeDER(
  reference: MetricSegment[],
  hypothesis: MetricSegment[],
  options: { frame?: number; collar?: number } = {},
): DERResult {
  const frame = options.frame ?? 0.01;
  const collar = options.collar ?? 0.25;
  const count = Math.ceil(duration(reference, hypothesis) / frame);
  const refFrames = frameSets(reference, count, frame);
  const hypFrames = frameSets(hypothesis, count, frame);
  const scored = scoredMask(reference, count, frame, collar);
  const mapping = optimalMapping(reference, hypothesis, frame);

  let missed = 0;
  let falseAlarm = 0;
  let confusion = 0;
  let totalReference = 0;
  for (let index = 0; index < count; index++) {
    if (!scored[index]) continue;
    const mapped = new Set<string>();
    for (const speaker of hypFrames[index]) {
      mapped.add(mapping[speaker] ?? `__unmapped_${speaker}`);
    }
    const referenceCount = refFrames[index].size;
    const hypothesisCount = mapped.size;
    let correct = 0;
    for (const speaker of refFrames[index]) if (mapped.has(speaker)) correct++;
    missed += Math.max(0, referenceCount - hypothesisCount);
    falseAlarm += Math.max(0, hypothesisCount - referenceCount);
    confusion += Math.min(referenceCount, hypothesisCount) - correct;
    totalReference += referenceCount;
  }

  const denominator = totalReference || 1;
  return {
    der: (missed + falseAlarm + confusion) / denominator,
    missed: missed / denominator,
    falseAlarm: falseAlarm / denominator,
    confusion: confusion / denominator,
    totalSpeech: totalReference * frame,
    mapping,
  };
}
