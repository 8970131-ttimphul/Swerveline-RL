/**
 * Deterministic PRNG utilities for procedural tracks and daily maps.
 */

export function hashSeed(seed: string | number): number {
  const str = String(seed).trim() || 'SWERVELINE-DEFAULT';
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + (i << 5);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 ^ (h2 >>> 13)) >>> 0;
}

export class SeededRandom {
  private state: number;

  constructor(seed: string | number) {
    this.state = hashSeed(seed) || 1;
  }

  /** Returns a float in [0, 1). */
  next(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Returns a float in [min, max). */
  range(min: number, max: number): number {
    return min + this.next() * (max - min);
  }

  /** Returns an integer in [min, max] inclusive. */
  int(min: number, max: number): number {
    return Math.floor(this.range(min, max + 1));
  }

  /** Picks one item deterministically from a non-empty array. */
  pick<T>(items: readonly T[]): T {
    return items[Math.floor(this.next() * items.length)];
  }

  /** Returns true with given probability p in [0, 1]. */
  chance(p: number): boolean {
    return this.next() < p;
  }
}

export function getDailySeed(date: Date = new Date()): string {
  const yyyy = date.getUTCFullYear();
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(date.getUTCDate()).padStart(2, '0');
  return `DAILY-${yyyy}-${mm}-${dd}`;
}

export function generateRandomSeed(): string {
  const words = [
    'APEX', 'DRIFT', 'RIDGE', 'CANYON', 'FROST', 'TURBO', 'SLIDE', 'CREST',
    'VALLEY', 'GLIDE', 'SPARK', 'RALLY', 'TERRA', 'BLITZ', 'VORTEX', 'SHIFT',
  ];
  const w1 = words[Math.floor(Math.random() * words.length)];
  const w2 = words[Math.floor(Math.random() * words.length)];
  const num = Math.floor(100 + Math.random() * 900);
  return `${w1}-${w2}-${num}`;
}
