/** F0.5 for one business. Finding nothing when there is nothing to find is a full score. */
export function f05(chosen: number[], answer: number[]): number {
  if (chosen.length === 0 && answer.length === 0) return 1;
  const hits = chosen.filter((row) => answer.includes(row)).length;
  return (1.25 * hits) / (chosen.length + 0.25 * answer.length);
}
