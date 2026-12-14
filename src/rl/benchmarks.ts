import { getDailySeed } from '../sim/prng';
import type { BiomeType } from '../sim/types';
import type { RecordedKeyRun } from './keyRecorder';
import type { LiveLeaderboardRun } from './leaderboardSync';

export interface HumanBenchmark {
  seed: string;
  label: string;
  biome: BiomeType;
  driverName: string;
  humanTimeMs: number;
  source: 'preset' | 'manual' | 'custom' | 'live';
  updatedAt: string;
  runId?: string;
  carColor?: string;
  hasGhost?: boolean;
}

export interface StoredRecordsState {
  benchmarks: Record<string, HumanBenchmark>;
  aiRuns: RecordedKeyRun[];
}

const STORAGE_KEY = 'swerveline_rl_studio_v1';

export function getPresetBenchmarks(): HumanBenchmark[] {
  const dailySeed = getDailySeed();
  return [
    {
      seed: dailySeed,
      label: 'Daily Track',
      biome: 'canyon',
      driverName: 'Default Target',
      humanTimeMs: 27400,
      source: 'preset',
      updatedAt: new Date().toISOString(),
    },
    {
      seed: 'APEX-CANYON-101',
      label: 'Canyon Switchbacks',
      biome: 'canyon',
      driverName: 'Default Target',
      humanTimeMs: 26500,
      source: 'preset',
      updatedAt: new Date().toISOString(),
    },
    {
      seed: 'FROST-RIDGE-404',
      label: 'Alpine Ice',
      biome: 'alpine',
      driverName: 'Default Target',
      humanTimeMs: 29900,
      source: 'preset',
      updatedAt: new Date().toISOString(),
    },
    {
      seed: 'TURBO-CREST-777',
      label: 'Highlands Sprint',
      biome: 'highlands',
      driverName: 'Default Target',
      humanTimeMs: 24750,
      source: 'preset',
      updatedAt: new Date().toISOString(),
    },
  ];
}

export function mergeLiveWorldRecords(
  current: Record<string, HumanBenchmark>,
  liveBySeed: Record<string, LiveLeaderboardRun>
): Record<string, HumanBenchmark> {
  const next: Record<string, HumanBenchmark> = { ...current };
  for (const [seed, run] of Object.entries(liveBySeed)) {
    const existing = next[seed];
    // Preserve custom user edits; upgrade presets/older live records or slower manual runs
    if (existing?.source === 'custom') {
      continue;
    }
    if (
      existing?.source === 'manual' &&
      existing.humanTimeMs <= run.timeMs
    ) {
      continue;
    }
    next[seed] = {
      seed,
      label:
        existing?.label ??
        (run.mode === 'daily' ? 'Daily Track' : 'Live WR Track'),
      biome: run.biome,
      driverName: run.playerName,
      humanTimeMs: run.timeMs,
      source: 'live',
      updatedAt: run.createdAtMs
        ? new Date(run.createdAtMs).toISOString()
        : new Date().toISOString(),
      runId: run.id,
      carColor: run.carColor,
      hasGhost: run.hasGhost,
    };
  }
  return next;
}

export function loadStoredRecords(): StoredRecordsState {
  const presets = getPresetBenchmarks();
  const defaultMap: Record<string, HumanBenchmark> = {};
  for (const b of presets) {
    defaultMap[b.seed] = b;
  }
  if (typeof window === 'undefined') {
    return { benchmarks: defaultMap, aiRuns: [] };
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { benchmarks: defaultMap, aiRuns: [] };
    const parsed = JSON.parse(raw) as Partial<StoredRecordsState>;
    const merged: Record<string, HumanBenchmark> = { ...defaultMap };
    if (parsed.benchmarks) {
      for (const [k, v] of Object.entries(parsed.benchmarks)) {
        // Refresh stale preset labels from old versions cleanly
        if (v.source === 'preset' && merged[k]) {
          merged[k] = { ...v, driverName: merged[k].driverName };
        } else {
          merged[k] = v;
        }
      }
    }
    return {
      benchmarks: merged,
      aiRuns: Array.isArray(parsed.aiRuns) ? parsed.aiRuns : [],
    };
  } catch {
    return { benchmarks: defaultMap, aiRuns: [] };
  }
}

export function saveStoredRecords(state: StoredRecordsState): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Ignore storage quota errors
  }
}

export function formatTimeMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '--:--.---';
  const clamped = Math.max(0, Math.round(ms));
  const mins = Math.floor(clamped / 60000);
  const secs = Math.floor((clamped % 60000) / 1000);
  const millis = clamped % 1000;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(millis).padStart(3, '0')}`;
}
