export function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .replace(/ё/g, "е")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export interface WERResult {
  wer: number;
  sub: number;
  del: number;
  ins: number;
  refWords: number;
}

/** Word Error Rate using Levenshtein distance with substitution/deletion/insertion backtrace. */
export function wer(reference: string, hypothesis: string): WERResult {
  const ref = normalizeText(reference).split(" ").filter(Boolean);
  const hyp = normalizeText(hypothesis).split(" ").filter(Boolean);
  const rows = ref.length;
  const columns = hyp.length;
  const distance: number[][] = Array.from({ length: rows + 1 }, () =>
    new Array<number>(columns + 1).fill(0),
  );
  for (let row = 0; row <= rows; row++) distance[row][0] = row;
  for (let column = 0; column <= columns; column++) distance[0][column] = column;

  for (let row = 1; row <= rows; row++) {
    for (let column = 1; column <= columns; column++) {
      const cost = ref[row - 1] === hyp[column - 1] ? 0 : 1;
      distance[row][column] = Math.min(
        distance[row - 1][column] + 1,
        distance[row][column - 1] + 1,
        distance[row - 1][column - 1] + cost,
      );
    }
  }

  let row = rows;
  let column = columns;
  let sub = 0;
  let del = 0;
  let ins = 0;
  while (row > 0 || column > 0) {
    const diagonal =
      row > 0 && column > 0
        ? distance[row - 1][column - 1] + (ref[row - 1] === hyp[column - 1] ? 0 : 1)
        : Infinity;
    if (row > 0 && column > 0 && distance[row][column] === diagonal) {
      if (ref[row - 1] !== hyp[column - 1]) sub++;
      row--;
      column--;
    } else if (row > 0 && distance[row][column] === distance[row - 1][column] + 1) {
      del++;
      row--;
    } else {
      ins++;
      column--;
    }
  }

  const refWords = rows || 1;
  return { wer: (sub + del + ins) / refWords, sub, del, ins, refWords };
}
