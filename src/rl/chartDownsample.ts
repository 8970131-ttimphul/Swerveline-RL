import type { GenerationStats } from './policy';

/**
 * Downsamples long RL training history into a bounded visual resolution while
 * preserving chronological order, the initial generation (Gen 0/1), the latest
 * generation, and local min/max extrema within each bucket so curves never
 * truncate or lose early training context past 140+ generations.
 */
export function downsampleHistory(
  history: GenerationStats[],
  maxPoints = 180
): GenerationStats[] {
  if (history.length <= 2 || history.length <= maxPoints) {
    return history;
  }

  const innerCount = history.length - 2;
  // Reserve slots for first + last, and pick up to 2 extrema (min & max) per bucket
  const targetBuckets = Math.max(4, Math.floor((maxPoints - 2) / 2));
  const bucketSize = innerCount / targetBuckets;

  const pickedIndices = new Set<number>();
  pickedIndices.add(0);
  pickedIndices.add(history.length - 1);

  for (let b = 0; b < targetBuckets; b++) {
    const start = 1 + Math.floor(b * bucketSize);
    const end = Math.min(history.length - 2, 1 + Math.floor((b + 1) * bucketSize) - 1);
    if (start > end) continue;

    let maxIdx = start;
    let minIdx = start;
    let bestTimeIdx = -1;

    for (let i = start; i <= end; i++) {
      const item = history[i];
      if (item.bestReward > history[maxIdx].bestReward) {
        maxIdx = i;
      }
      if (item.meanReward < history[minIdx].meanReward) {
        minIdx = i;
      }
      if (
        item.bestTimeMs !== null &&
        (bestTimeIdx === -1 || item.bestTimeMs < (history[bestTimeIdx].bestTimeMs ?? Infinity))
      ) {
        bestTimeIdx = i;
      }
    }

    pickedIndices.add(minIdx);
    pickedIndices.add(maxIdx);
    if (bestTimeIdx !== -1) {
      pickedIndices.add(bestTimeIdx);
    }
  }

  return Array.from(pickedIndices)
    .sort((a, b) => a - b)
    .map((idx) => history[idx]);
}
