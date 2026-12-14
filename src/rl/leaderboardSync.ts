import type { BiomeType, GhostFrame, GhostRecording, MapMode } from '../sim/types';

export const SWERVELINE_FIREBASE_PROJECT = 'gen-lang-client-0008362924';
export const SWERVELINE_FIRESTORE_DB =
  'ai-studio-swervledrift-b7608b95-5a19-41c9-80dd-09ab40aec9e3';
export const FIRESTORE_DOCUMENTS_BASE = `https://firestore.googleapis.com/v1/projects/${SWERVELINE_FIREBASE_PROJECT}/databases/${SWERVELINE_FIRESTORE_DB}/documents`;

export interface LiveLeaderboardRun {
  id: string;
  playerUid: string;
  playerName: string;
  carColor: string;
  seed: string;
  mode: MapMode;
  biome: BiomeType;
  timeMs: number;
  maxSpeed: number;
  maxBackwardSpeed: number;
  usedFrenzy: boolean;
  hasGhost: boolean;
  createdAtMs: number;
}

interface FirestoreFieldValue {
  stringValue?: string;
  integerValue?: string | number;
  doubleValue?: number | string;
  booleanValue?: boolean;
  timestampValue?: string;
  nullValue?: null;
  arrayValue?: { values?: FirestoreFieldValue[] };
  mapValue?: { fields?: Record<string, FirestoreFieldValue> };
}

export interface FirestoreRawDocument {
  name?: string;
  fields?: Record<string, FirestoreFieldValue>;
  createTime?: string;
}

const LIVE_CACHE_KEY = 'swerveline_live_leaderboard_cache_v1';
const ghostMemoryCache = new Map<string, GhostRecording | null>();

export function decodeFirestoreValue(val: FirestoreFieldValue | undefined): unknown {
  if (!val) return undefined;
  if ('stringValue' in val) return val.stringValue ?? '';
  if ('integerValue' in val) return Number(val.integerValue);
  if ('doubleValue' in val) return Number(val.doubleValue);
  if ('booleanValue' in val) return Boolean(val.booleanValue);
  if ('timestampValue' in val) return val.timestampValue;
  if ('nullValue' in val) return null;
  if ('arrayValue' in val) {
    return (val.arrayValue?.values ?? []).map((item) => decodeFirestoreValue(item));
  }
  if ('mapValue' in val) {
    const out: Record<string, unknown> = {};
    const fields = val.mapValue?.fields ?? {};
    for (const [k, v] of Object.entries(fields)) {
      out[k] = decodeFirestoreValue(v);
    }
    return out;
  }
  return undefined;
}

function sanitizeColor(raw: unknown): string {
  const s = typeof raw === 'string' ? raw.trim() : '';
  return /^#[0-9a-fA-F]{6}$/.test(s) ? s.toUpperCase() : '#10B981';
}

function sanitizeBiome(raw: unknown): BiomeType {
  if (raw === 'canyon' || raw === 'alpine' || raw === 'coastal' || raw === 'highlands') {
    return raw;
  }
  return 'canyon';
}

function sanitizeMode(raw: unknown): MapMode {
  if (raw === 'daily' || raw === 'seeded' || raw === 'random') {
    return raw;
  }
  return 'seeded';
}

function extractDocId(name: string | undefined): string {
  if (!name) return '';
  const idx = name.lastIndexOf('/');
  return idx >= 0 ? name.slice(idx + 1) : name;
}

export function parseLeaderboardRunDoc(doc: FirestoreRawDocument): LiveLeaderboardRun | null {
  const fields = doc.fields;
  if (!fields) return null;

  const id = extractDocId(doc.name);
  const seed = String(decodeFirestoreValue(fields.seed) ?? '').trim();
  const timeMs = Number(decodeFirestoreValue(fields.timeMs));
  const isPublic = Boolean(decodeFirestoreValue(fields.isPublic));

  if (!id || !seed || !Number.isFinite(timeMs) || timeMs <= 0 || !isPublic) {
    return null;
  }

  const createdRaw = decodeFirestoreValue(fields.createdAt) ?? doc.createTime;
  const createdAtMs =
    typeof createdRaw === 'string' ? Date.parse(createdRaw) || 0 : 0;

  return {
    id,
    playerUid: String(decodeFirestoreValue(fields.playerUid) ?? ''),
    playerName: String(decodeFirestoreValue(fields.playerName) ?? 'Driver').trim() || 'Driver',
    carColor: sanitizeColor(decodeFirestoreValue(fields.carColor)),
    seed,
    mode: sanitizeMode(decodeFirestoreValue(fields.mode)),
    biome: sanitizeBiome(decodeFirestoreValue(fields.biome)),
    timeMs: Math.round(timeMs),
    maxSpeed: Number(decodeFirestoreValue(fields.maxSpeed) ?? 0) || 0,
    maxBackwardSpeed: Number(decodeFirestoreValue(fields.maxBackwardSpeed) ?? 0) || 0,
    usedFrenzy: Boolean(decodeFirestoreValue(fields.usedFrenzy)),
    hasGhost: decodeFirestoreValue(fields.hasGhost) !== false,
    createdAtMs,
  };
}

export function parseGhostRecordingDoc(
  doc: FirestoreRawDocument,
  fallbackMeta?: Partial<Pick<LiveLeaderboardRun, 'id' | 'playerName' | 'carColor' | 'timeMs' | 'seed'>>
): GhostRecording | null {
  const fields = doc.fields;
  if (!fields) return null;

  const rawFrames = decodeFirestoreValue(fields.frames);
  if (!Array.isArray(rawFrames) || rawFrames.length === 0) return null;

  const frames: GhostFrame[] = [];
  for (const entry of rawFrames) {
    if (!entry || typeof entry !== 'object') continue;
    const f = entry as Record<string, unknown>;
    const t = Number(f.t);
    const x = Number(f.x);
    const y = Number(f.y);
    const z = Number(f.z);
    const yaw = Number(f.yaw);
    const pitch = Number(f.pitch);
    const roll = Number(f.roll);
    const steerAngle = Number(f.steerAngle);
    if (
      !Number.isFinite(t) ||
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z) ||
      !Number.isFinite(yaw) ||
      !Number.isFinite(pitch) ||
      !Number.isFinite(roll) ||
      !Number.isFinite(steerAngle)
    ) {
      continue;
    }
    const frame: GhostFrame = {
      t,
      x,
      y,
      z,
      yaw,
      pitch,
      roll,
      steerAngle,
      frenzyMode: Boolean(f.frenzyMode),
    };
    if (typeof f.keys === 'number' && Number.isInteger(f.keys)) {
      frame.keys = f.keys;
    }
    frames.push(frame);
  }

  if (frames.length === 0) return null;
  frames.sort((a, b) => a.t - b.t);

  const id = String(decodeFirestoreValue(fields.runId) ?? fallbackMeta?.id ?? extractDocId(doc.name));
  const seed = String(decodeFirestoreValue(fields.seed) ?? fallbackMeta?.seed ?? '');
  const label = String(decodeFirestoreValue(fields.playerName) ?? fallbackMeta?.playerName ?? 'Human WR').trim() || 'Human WR';
  const carColor = sanitizeColor(decodeFirestoreValue(fields.carColor) ?? fallbackMeta?.carColor);
  const timeMs = Number(decodeFirestoreValue(fields.timeMs) ?? fallbackMeta?.timeMs ?? Math.round(frames[frames.length - 1].t * 1000));

  const createdAtRaw = decodeFirestoreValue(fields.createdAt) ?? doc.createTime;
  const createdAt =
    typeof createdAtRaw === 'string' && createdAtRaw.trim()
      ? createdAtRaw
      : new Date().toISOString();

  return {
    id,
    label,
    carColor,
    seed,
    timeMs,
    createdAt,
    frames,
  };
}

/**
 * Picks the fastest valid run for every seed present in the leaderboard list.
 */
export function aggregateTrackWorldRecords(
  runs: LiveLeaderboardRun[]
): Record<string, LiveLeaderboardRun> {
  const bestBySeed: Record<string, LiveLeaderboardRun> = {};
  for (const run of runs) {
    const existing = bestBySeed[run.seed];
    if (
      !existing ||
      run.timeMs < existing.timeMs ||
      (run.timeMs === existing.timeMs && run.hasGhost && !existing.hasGhost)
    ) {
      bestBySeed[run.seed] = run;
    }
  }
  return bestBySeed;
}

export function loadCachedLiveRuns(): LiveLeaderboardRun[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(LIVE_CACHE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as LiveLeaderboardRun[]) : [];
  } catch {
    return [];
  }
}

function saveCachedLiveRuns(runs: LiveLeaderboardRun[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(LIVE_CACHE_KEY, JSON.stringify(runs.slice(0, 500)));
  } catch {
    // Ignore storage quota issues
  }
}

export async function fetchLiveLeaderboardRuns(limit = 500): Promise<LiveLeaderboardRun[]> {
  const res = await fetch(`${FIRESTORE_DOCUMENTS_BASE}:runQuery`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: typeof AbortSignal !== 'undefined' && 'timeout' in AbortSignal ? AbortSignal.timeout(9000) : undefined,
    body: JSON.stringify({
      structuredQuery: {
        from: [{ collectionId: 'raceTimes' }],
        where: {
          fieldFilter: {
            field: { fieldPath: 'isPublic' },
            op: 'EQUAL',
            value: { booleanValue: true },
          },
        },
        limit,
      },
    }),
  });

  if (!res.ok) {
    throw new Error(`Leaderboard request failed (${res.status})`);
  }

  const rows = (await res.json()) as Array<{ document?: FirestoreRawDocument }>;
  const runs: LiveLeaderboardRun[] = [];
  for (const row of rows) {
    if (!row.document) continue;
    const parsed = parseLeaderboardRunDoc(row.document);
    if (parsed) runs.push(parsed);
  }
  runs.sort((a, b) => a.timeMs - b.timeMs);
  saveCachedLiveRuns(runs);
  return runs;
}

export async function fetchLiveGhostRecording(
  run: Pick<LiveLeaderboardRun, 'id' | 'playerName' | 'carColor' | 'timeMs' | 'seed' | 'hasGhost'>
): Promise<GhostRecording | null> {
  if (ghostMemoryCache.has(run.id)) {
    return ghostMemoryCache.get(run.id) ?? null;
  }

  try {
    const res = await fetch(
      `${FIRESTORE_DOCUMENTS_BASE}/raceGhosts/${encodeURIComponent(run.id)}`,
      {
        signal:
          typeof AbortSignal !== 'undefined' && 'timeout' in AbortSignal
            ? AbortSignal.timeout(8000)
            : undefined,
      }
    );
    if (res.status === 404) {
      ghostMemoryCache.set(run.id, null);
      return null;
    }
    if (!res.ok) {
      return null;
    }
    const doc = (await res.json()) as FirestoreRawDocument;
    const ghost = parseGhostRecordingDoc(doc, run);
    ghostMemoryCache.set(run.id, ghost);
    return ghost;
  } catch {
    return null;
  }
}
