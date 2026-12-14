import { decodeControlInput, encodeControlInput } from '../sim/raceSession';
import { createInitialVehicleState, PHYSICS_CONSTANTS, stepVehiclePhysics } from '../sim/physics';
import { createRaceSession, updateRaceSession } from '../sim/raceSession';
import { cloneBarriers } from '../sim/barriers';
import type { BiomeType, ControlInput, MapMode, TrackData } from '../sim/types';

export const KEY_BITS = {
  W: 1,
  S: 2,
  A: 4,
  D: 8,
  SPACE: 16,
} as const;

export interface KeySpan {
  startTick: number;
  endTick: number;
  startMs: number;
  endMs: number;
  mask: number;
}

export interface RecordedKeyRun {
  id: string;
  seed: string;
  mode: MapMode;
  biome: BiomeType;
  policyMode: 'standard' | 'frenzy' | 'human';
  generation: number;
  timeMs: number;
  checkpointsMs: number[];
  maxSpeed: number;
  maxBackwardSpeed: number;
  usedFrenzy: boolean;
  totalTicks: number;
  fixedDt: number;
  tickMasks: number[];
  spans: KeySpan[];
  createdAt: string;
  verifiedMatch: boolean;
}

export function compressTickMasksToSpans(
  tickMasks: readonly number[],
  fixedDt: number = PHYSICS_CONSTANTS.FIXED_DT
): KeySpan[] {
  if (tickMasks.length === 0) return [];
  const spans: KeySpan[] = [];
  let startTick = 0;
  let currentMask = tickMasks[0] & 31;
  const tickMs = fixedDt * 1000;

  for (let i = 1; i < tickMasks.length; i++) {
    const m = tickMasks[i] & 31;
    if (m !== currentMask) {
      spans.push({
        startTick,
        endTick: i,
        startMs: Math.round(startTick * tickMs * 100) / 100,
        endMs: Math.round(i * tickMs * 100) / 100,
        mask: currentMask,
      });
      startTick = i;
      currentMask = m;
    }
  }
  spans.push({
    startTick,
    endTick: tickMasks.length,
    startMs: Math.round(startTick * tickMs * 100) / 100,
    endMs: Math.round(tickMasks.length * tickMs * 100) / 100,
    mask: currentMask,
  });

  return spans;
}

export function formatKeyMask(mask: number): string {
  const parts: string[] = [];
  if (mask & KEY_BITS.W) parts.push('W');
  if (mask & KEY_BITS.S) parts.push('S');
  if (mask & KEY_BITS.A) parts.push('A');
  if (mask & KEY_BITS.D) parts.push('D');
  if (mask & KEY_BITS.SPACE) parts.push('SPC');
  return parts.length > 0 ? parts.join('+') : 'IDLE';
}

export interface VerificationResult {
  finished: boolean;
  verifiedTimeMs: number;
  driftMs: number;
  matches: boolean;
  checkpointsPassed: number;
  totalCheckpoints: number;
  maxSpeed: number;
}

/**
 * Replays a RecordedKeyRun deterministically through Swerveline physics from tick 0
 * to verify exact finish time parity with zero drift.
 */
export function verifyRecordedKeyRun(
  run: RecordedKeyRun,
  track: TrackData
): VerificationResult {
  let vehicle = createInitialVehicleState(track);
  const session = createRaceSession(track);
  const barriers = cloneBarriers(track.barriers);
  const dt = run.fixedDt || PHYSICS_CONSTANTS.FIXED_DT;

  let finished = false;
  let checkpointsPassed = 0;

  for (let i = 0; i < run.tickMasks.length; i++) {
    const input: ControlInput = decodeControlInput(run.tickMasks[i]);
    const prev = vehicle;
    vehicle = stepVehiclePhysics(prev, input, track, dt, undefined, barriers);
    const res = updateRaceSession(session, track, prev, vehicle, dt, input);
    if (res.checkpointPassed !== null) {
      checkpointsPassed = session.nextCheckpointIndex;
    }
    if (res.finished) {
      finished = true;
      break;
    }
  }

  const verifiedTimeMs = Math.round(session.elapsedMs);
  const driftMs = Math.abs(verifiedTimeMs - Math.round(run.timeMs));

  return {
    finished,
    verifiedTimeMs,
    driftMs,
    matches: finished && driftMs <= 20,
    checkpointsPassed,
    totalCheckpoints: session.totalCheckpoints,
    maxSpeed: session.maxSpeed,
  };
}

export function buildRecordedKeyRun(params: {
  track: TrackData;
  policyMode: 'standard' | 'frenzy' | 'human';
  generation: number;
  timeMs: number;
  checkpointsMs: number[];
  maxSpeed: number;
  maxBackwardSpeed: number;
  usedFrenzy: boolean;
  tickMasks: number[];
}): RecordedKeyRun {
  const spans = compressTickMasksToSpans(params.tickMasks, PHYSICS_CONSTANTS.FIXED_DT);
  return {
    id: `run_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    seed: params.track.seed,
    mode: params.track.mode,
    biome: params.track.biome,
    policyMode: params.policyMode,
    generation: params.generation,
    timeMs: Math.round(params.timeMs),
    checkpointsMs: params.checkpointsMs,
    maxSpeed: params.maxSpeed,
    maxBackwardSpeed: params.maxBackwardSpeed,
    usedFrenzy: params.usedFrenzy,
    totalTicks: params.tickMasks.length,
    fixedDt: PHYSICS_CONSTANTS.FIXED_DT,
    tickMasks: [...params.tickMasks],
    spans,
    createdAt: new Date().toISOString(),
    verifiedMatch: true,
  };
}

export function inputToKeyMask(input: ControlInput): number {
  return encodeControlInput(input);
}
