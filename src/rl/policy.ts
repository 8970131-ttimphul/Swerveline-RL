import {
  createInitialVehicleState,
  GEAR_UPSHIFT_SPEEDS,
  PHYSICS_CONSTANTS,
  stepVehiclePhysics,
} from '../sim/physics';
import { createRaceSession, encodeControlInput, updateRaceSession } from '../sim/raceSession';
import { sampleTrackAt } from '../sim/trackGen';
import type { ControlInput, TrackData, VehicleState } from '../sim/types';
import {
  extractObservation,
  getActiveTargetGate,
  OBS_DIM,
  type RLModelId,
  type SensorSnapshot,
} from './observations';
import { buildRecordedKeyRun, type RecordedKeyRun } from './keyRecorder';

export type { RLModelId } from './observations';
export type PolicyMode = 'standard' | 'frenzy';

// Residual MLP Policy:
//   h = tanh(W1 * x + b1)       [OBS_DIM(30) -> HIDDEN(8)]
//   y = W2 * h + Wskip * x + b2 [HIDDEN(8) + OBS_DIM(30) -> ACT_DIM(4)]
export const HIDDEN_DIM = 8;
export const ACT_DIM = 4;

const W1_SIZE = OBS_DIM * HIDDEN_DIM; // 240
const B1_SIZE = HIDDEN_DIM; // 8
const W2_SIZE = HIDDEN_DIM * ACT_DIM; // 32
const WSKIP_SIZE = OBS_DIM * ACT_DIM; // 120
const B2_SIZE = ACT_DIM; // 4

export const PARAM_COUNT = W1_SIZE + B1_SIZE + W2_SIZE + WSKIP_SIZE + B2_SIZE; // 404

export interface RolloutResult {
  reward: number;
  finished: boolean;
  timeMs: number;
  maxProgress: number;
  checkpointsPassed: number;
  totalCheckpoints: number;
  maxSpeed: number;
  maxBackwardSpeed: number;
  usedFrenzy: boolean;
  offTrackTicks: number;
  tippedOver: boolean;
  totalTicks: number;
  checkpointsMs: number[];
  tickMasks?: number[];
  trajectory?: Array<{ x: number; y: number; z: number; yaw: number; frenzyMode: boolean }>;
}

export interface GenerationStats {
  generation: number;
  meanReward: number;
  bestReward: number;
  bestTimeMs: number | null;
  bestProgress: number;
  finishRate: number;
  bestSpeed: number;
  sigma: number;
  improved: boolean;
}

export interface TrainingAttempt {
  id: string;
  generation: number;
  modelId: RLModelId;
  branchLabel: string;
  timeMs: number;
  finished: boolean;
  checkpointsPassed: number;
  totalCheckpoints: number;
  maxProgress: number;
  maxSpeed: number;
  offTrackPct: number;
  reward: number;
  theta: Float32Array;
  trajectory?: Array<{ x: number; y: number; z: number; yaw: number; frenzyMode: boolean }>;
}

export interface ShadowCorridorPoint {
  x: number;
  z: number;
  t: number;
  yaw: number;
  speed: number;
  cumDist: number;
}

export interface TrainerState {
  modelId: RLModelId;
  policyMode: PolicyMode;
  generation: number;
  theta: Float32Array;
  bestTheta: Float32Array;
  bestReward: number;
  bestTimeMs: number | null;
  bestCheckpointsMs?: number[];
  bestProgress: number;
  bestSpeed: number;
  sigma: number;
  learningRate: number;
  momentum: Float32Array;
  history: GenerationStats[];
  rngState: number;
  attempts: TrainingAttempt[];
  branchIndex: number;
  branchTheta?: Float32Array;
  branchMomentum?: Float32Array;
  branchSigma?: number;
  branchBestReward?: number;
  branchGens?: number;
  shadowCorridor?: ShadowCorridorPoint[];
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function nextRand(state: { s: number }): number {
  let t = (state.s += 0x6d2b79f5);
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function nextGaussian(state: { s: number }): number {
  const u1 = Math.max(1e-7, nextRand(state));
  const u2 = nextRand(state);
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function createInitialWeights(
  seedNum: number = 1337,
  mode: PolicyMode = 'standard',
  modelId: RLModelId = 'ttimphul-v1.0'
): Float32Array {
  const theta = new Float32Array(PARAM_COUNT);
  const rng = { s: seedNum | 1 };
  for (let i = 0; i < PARAM_COUNT; i++) {
    theta[i] = nextGaussian(rng) * 0.04;
  }
  const wSkipOffset = W1_SIZE + B1_SIZE + W2_SIZE;
  if (mode === 'standard') {
    // Gentle prior linking gate & road lookahead bearings directly to steering (action 1)
    theta[wSkipOffset + 1 * OBS_DIM + 18] += 1.4;
    theta[wSkipOffset + 1 * OBS_DIM + 7] += 0.5;
  }
  const b2Offset = wSkipOffset + WSKIP_SIZE;
  theta[b2Offset + 0] = mode === 'standard' ? 0.35 : -0.1;
  theta[b2Offset + 1] = 0.0;
  theta[b2Offset + 2] = -0.35;
  theta[b2Offset + 3] = mode === 'frenzy' ? 0.35 : -0.35;
  return theta;
}

export function createTrainerState(
  policyMode: PolicyMode = 'standard',
  seedNum: number = 202612,
  modelId: RLModelId = 'ttimphul-v1.0'
): TrainerState {
  const theta = createInitialWeights(seedNum, policyMode, modelId);
  return {
    modelId,
    policyMode,
    generation: 0,
    theta,
    bestTheta: new Float32Array(theta),
    bestReward: -Infinity,
    bestTimeMs: null,
    bestProgress: 0,
    bestSpeed: 0,
    sigma: 0.28,
    learningRate: 0.19,
    momentum: new Float32Array(PARAM_COUNT),
    history: [],
    rngState: seedNum | 1,
    attempts: [],
    branchIndex: 1,
  };
}

const _hidden = new Float32Array(HIDDEN_DIM);
const _logits = new Float32Array(ACT_DIM);

export function forwardPolicy(
  theta: Float32Array,
  obs: Float32Array,
  logitsOut: Float32Array = _logits
): Float32Array {
  const b1Offset = W1_SIZE;
  const w2Offset = b1Offset + B1_SIZE;
  const wSkipOffset = w2Offset + W2_SIZE;
  const b2Offset = wSkipOffset + WSKIP_SIZE;

  for (let h = 0; h < HIDDEN_DIM; h++) {
    let sum = theta[b1Offset + h];
    const row = h * OBS_DIM;
    for (let i = 0; i < OBS_DIM; i++) {
      sum += theta[row + i] * obs[i];
    }
    _hidden[h] = Math.tanh(sum);
  }

  for (let a = 0; a < ACT_DIM; a++) {
    let sum = theta[b2Offset + a];
    const rowH = w2Offset + a * HIDDEN_DIM;
    for (let h = 0; h < HIDDEN_DIM; h++) {
      sum += theta[rowH + h] * _hidden[h];
    }
    const rowS = wSkipOffset + a * OBS_DIM;
    for (let i = 0; i < OBS_DIM; i++) {
      sum += theta[rowS + i] * obs[i];
    }
    logitsOut[a] = sum;
  }

  return logitsOut;
}

export interface SteerSmootherState {
  smoothedSteer: number;
  activeDir: -1 | 0 | 1;
  holdTicks: number;
}

export function createSteerSmoother(): SteerSmootherState {
  return { smoothedSteer: 0, activeDir: 0, holdTicks: 0 };
}

export function resetSteerSmoother(state: SteerSmootherState): void {
  state.smoothedSteer = 0;
  state.activeDir = 0;
  state.holdTicks = 0;
}

export function logitsToControlInput(
  logits: Float32Array,
  steerSmoother?: SteerSmootherState
): ControlInput {
  const throttleLogit = logits[0];
  const steerLogit = logits[1];
  const handbrakeLogit = logits[2];
  const reverseLogit = logits[3];

  let throttle = throttleLogit > 0;
  let reverse = reverseLogit > 0.2;
  if (throttle && reverse) {
    if (throttleLogit >= reverseLogit) reverse = false;
    else throttle = false;
  }

  let left = false;
  let right = false;

  if (steerSmoother) {
    // Light spike filtering (low phase lag) + wider straightaway deadband with clean hysteresis
    steerSmoother.smoothedSteer = steerSmoother.smoothedSteer * 0.25 + steerLogit * 0.75;
    const s = steerSmoother.smoothedSteer;
    let nextDir: -1 | 0 | 1 = steerSmoother.activeDir;

    if (steerSmoother.activeDir === 0) {
      if (s < -0.22) nextDir = -1;
      else if (s > 0.22) nextDir = 1;
    } else if (steerSmoother.activeDir === -1) {
      if (s > 0.22) nextDir = s > 0.45 ? 1 : 0;
      else if (s > -0.12) nextDir = 0;
    } else {
      if (s < -0.22) nextDir = s < -0.45 ? -1 : 0;
      else if (s < 0.12) nextDir = 0;
    }

    steerSmoother.activeDir = nextDir;
    left = nextDir === -1;
    right = nextDir === 1;
  } else {
    left = steerLogit < -0.1;
    right = steerLogit > 0.1;
  }

  const handbrake = handbrakeLogit > 0.45;

  return { throttle, reverse, left, right, handbrake };
}

export function evaluateStepPolicy(
  theta: Float32Array,
  vehicle: VehicleState,
  track: TrackData,
  obsBuf: Float32Array,
  policyMode: PolicyMode,
  nextCheckpointIndex: number = 0,
  modelId: RLModelId = 'ttimphul-v1.0',
  steerSmoother?: SteerSmootherState
): { input: ControlInput; sensors: SensorSnapshot | null } {
  const sensors = extractObservation(
    vehicle,
    track,
    obsBuf,
    policyMode === 'frenzy',
    undefined,
    nextCheckpointIndex,
    false,
    modelId
  );
  const logits = forwardPolicy(theta, obsBuf);
  const input = logitsToControlInput(
    logits,
    modelId === 'ttimphul-v1.1' ? steerSmoother : undefined
  );
  return { input, sensors };
}

function fastLateralOffset(vehicle: VehicleState, track: TrackData): number {
  const s = track.samples[vehicle.nearestSampleIndex];
  if (!s) return 0;
  return (vehicle.x - s.x) * s.rx + (vehicle.z - s.z) * s.rz;
}

const _rolloutObsBuf = new Float32Array(OBS_DIM);

/**
 * Evaluates a single deterministic 60Hz rollout on `track` optimizing:
 * - ttimphul-v1.0: 4-pillar hybrid road + checkpoint line, upshift boost, flip-abort
 * - ttimphul-v1.1: Exact ttimphul-v1.0 method enhanced with wider straight deadband & steering-jitter penalty
 * - shadow-v.1.0: WR ghost corridor guidance followed by lap-time speed optimization
 */
export function evaluatePolicyRollout(
  theta: Float32Array,
  track: TrackData,
  policyMode: PolicyMode,
  options: {
    maxTicks?: number;
    recordKeys?: boolean;
    recordTrajectory?: boolean;
    earlyStop?: boolean;
    bestCheckpointsMs?: readonly number[];
    modelId?: RLModelId;
    shadowCorridor?: readonly ShadowCorridorPoint[];
    corridorRelax?: number;
  } = {}
): RolloutResult {
  const modelId: RLModelId = options.modelId ?? 'ttimphul-v1.0';
  const isV11 = modelId === 'ttimphul-v1.1';
  const isShadow = modelId === 'shadow-v.1.0';
  const shadowCorridor = isShadow ? options.shadowCorridor : undefined;
  const hasCorridor = !!(shadowCorridor && shadowCorridor.length >= 2);
  const corridorRelax = options.corridorRelax ?? 1.0;
  const steerSmoother = isV11 ? createSteerSmoother() : undefined;
  const maxTicks = options.maxTicks ?? 3600;
  const earlyStop = options.earlyStop ?? true;
  const bestCheckpointsMs = options.bestCheckpointsMs;
  const dt = PHYSICS_CONSTANTS.FIXED_DT;

  const checkpointBonus = 650;
  const gateClosureGain = 4.5;
  const finishBaseBonus = 3200;
  const finishPaceMult = 240;
  const maxLatLeash = hasCorridor ? 24.0 : 12.0;
  const maxStaleTicks = 180;
  const splitRatioLimit = 1.35;
  const splitPaddingMs = 2500;

  let vehicle = createInitialVehicleState(track);
  let nextVehicleBuf: VehicleState = createInitialVehicleState(track);
  const session = createRaceSession(track);
  const barriers = track.barriers;
  const obsBuf = _rolloutObsBuf;

  const tickMasks: number[] | undefined = options.recordKeys ? [] : undefined;
  const trajectory = options.recordTrajectory
    ? [{ x: vehicle.x, y: vehicle.y, z: vehicle.z, yaw: vehicle.yaw, frenzyMode: false }]
    : undefined;
  const checkpointsMs: number[] = [];

  let reward = 0;
  let maxProgress = vehicle.progress;
  let offTrackTicks = 0;
  let staleTicks = 0;
  let totalTicks = 0;
  let finished = false;
  let prevGear = vehicle.gear;
  let prevSteerDir = 0;
  let penalizedFlip = false;
  let corridorIdx = 0;
  let maxCorridorDist = 0;

  let activeGate = getActiveTargetGate(track, session.nextCheckpointIndex);
  let minDistToGate = Math.hypot(vehicle.x - activeGate.x, vehicle.z - activeGate.z);

  for (let tick = 0; tick < maxTicks; tick++) {
    totalTicks = tick + 1;
    const latOff = fastLateralOffset(vehicle, track);
    extractObservation(
      vehicle,
      track,
      obsBuf,
      policyMode === 'frenzy',
      latOff,
      session.nextCheckpointIndex,
      true,
      modelId
    );
    const logits = forwardPolicy(theta, obsBuf);
    const input = logitsToControlInput(logits, steerSmoother);

    if (isV11) {
      const steerDir = (input.right ? 1 : 0) - (input.left ? 1 : 0);
      if (tick > 0 && steerDir !== prevSteerDir) {
        reward -= steerDir * prevSteerDir === -1 ? 1.1 : 0.32;
      }
      prevSteerDir = steerDir;
      if (Math.abs(obsBuf[7]) < 0.08 && Math.abs(vehicle.angularVelY) > 0.55) {
        reward -= Math.abs(vehicle.angularVelY) * 0.12;
      }
    }

    if (tickMasks) {
      tickMasks.push(encodeControlInput(input));
    }

    const prev = vehicle;
    vehicle = stepVehiclePhysics(prev, input, track, dt, undefined, barriers, nextVehicleBuf);
    nextVehicleBuf = prev;

    if (trajectory && tick % 3 === 0) {
      trajectory.push({
        x: vehicle.x,
        y: vehicle.y,
        z: vehicle.z,
        yaw: vehicle.yaw,
        frenzyMode: vehicle.frenzyMode,
      });
    }

    // 1. Ordered checkpoint completion & direct gate-distance closure
    const res = updateRaceSession(session, track, prev, vehicle, dt, input);
    if (res.checkpointPassed !== null) {
      checkpointsMs.push(Math.round(session.elapsedMs));
      reward += checkpointBonus;
      activeGate = getActiveTargetGate(track, session.nextCheckpointIndex);
      minDistToGate = Math.hypot(vehicle.x - activeGate.x, vehicle.z - activeGate.z);
      staleTicks = 0;
    } else {
      const distNow = Math.hypot(vehicle.x - activeGate.x, vehicle.z - activeGate.z);
      if (distNow < minDistToGate - 0.015) {
        const closed = minDistToGate - distNow;
        reward += closed * gateClosureGain;
        minDistToGate = distNow;
        staleTicks = 0;
      } else {
        staleTicks++;
      }
    }

    // WR Ghost Corridor Guidance for shadow-v.1.0
    if (hasCorridor && shadowCorridor) {
      const searchEnd = Math.min(shadowCorridor.length - 1, corridorIdx + 28);
      let bestIdx = corridorIdx;
      let bestDistSq = Infinity;
      for (let k = corridorIdx; k <= searchEnd; k++) {
        const p = shadowCorridor[k];
        const dx = vehicle.x - p.x;
        const dz = vehicle.z - p.z;
        const d2 = dx * dx + dz * dz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestIdx = k;
        }
      }
      corridorIdx = bestIdx;
      const wp = shadowCorridor[corridorIdx];
      const distToWr = Math.sqrt(bestDistSq);

      if (wp.cumDist > maxCorridorDist) {
        reward += (wp.cumDist - maxCorridorDist) * 2.4;
        maxCorridorDist = wp.cumDist;
      }

      if (distToWr <= 6.5) {
        reward += (1 - distToWr / 6.5) * 0.65;
      } else {
        reward -= (distToWr - 6.5) * 0.38 * corridorRelax;
      }

      if (corridorIdx > Math.floor(shadowCorridor.length * 0.08)) {
        const elapsedSec = totalTicks * dt;
        if (elapsedSec < wp.t) {
          reward += Math.min(2.2, (wp.t - elapsedSec) * 1.5);
        }
      }

      if (earlyStop && distToWr > 22.0 && tick > 55) {
        reward -= 140;
        break;
      }
    }

    if (vehicle.progress > maxProgress) {
      maxProgress = vehicle.progress;
    }

    if (!vehicle.onTrack) {
      offTrackTicks++;
    }

    // 2. Speed, Frenzy & surface-aware cornering moderation (zero off-road penalty)
    if (policyMode === 'frenzy') {
      if (vehicle.frenzyMode) {
        reward += vehicle.backwardSpeed * 0.026;
      } else {
        const curS = track.samples[vehicle.nearestSampleIndex];
        const fx = -Math.sin(vehicle.yaw);
        const fz = -Math.cos(vehicle.yaw);
        const facingAlign = curS ? fx * curS.tx + fz * curS.tz : 1;
        reward += vehicle.backwardSpeed * 0.009 + Math.max(0, -facingAlign) * 0.35;
      }
    } else {
      reward += Math.max(0, vehicle.forwardSpeed) * 0.008;
      if (vehicle.surface !== 'asphalt' && Math.abs(vehicle.lateralSpeed) > 14) {
        reward -= 0.08;
      }

      // 3. 7-speed gear momentum: reward upshift boosts, hold G5-G7, penalize gear drops
      if (!vehicle.frenzyMode) {
        if (vehicle.gear > prevGear && vehicle.forwardSpeed > 5) {
          reward += 24 + vehicle.gear * 7;
        } else if (vehicle.gear < prevGear && tick > 30) {
          reward -= 18 + prevGear * 4.0;
        }
        if (vehicle.gear >= 5) {
          reward += (vehicle.gear - 4) * 0.35;
        }
      }
    }
    prevGear = vehicle.gear;

    // Per-tick time pressure so direct high-gear lines outscore slow loops
    reward -= 0.35;

    // 4. Anti-flip stability: warn past 0.65 rad roll and abort immediately on flip
    const absRoll = Math.abs(vehicle.roll);
    if (absRoll > 0.65 && !vehicle.tippedOver) {
      reward -= (absRoll - 0.65) * 3.0;
    }

    if (vehicle.tippedOver) {
      if (!penalizedFlip) {
        penalizedFlip = true;
        reward -= 450;
      }
      if (earlyStop) {
        break;
      }
    }

    if (res.finished) {
      finished = true;
      const finishSec = session.elapsedMs / 1000;
      reward += finishBaseBonus + Math.max(0, 90 - finishSec) * finishPaceMult;
      if (hasCorridor && shadowCorridor) {
        const wrFinishSec = shadowCorridor[shadowCorridor.length - 1].t;
        if (wrFinishSec > 0 && finishSec < wrFinishSec) {
          reward += (wrFinishSec - finishSec) * 450;
        }
      }
      break;
    }

    if (earlyStop) {
      const halfW = track.samples[vehicle.nearestSampleIndex]?.halfWidth ?? 8;
      const latAfter = fastLateralOffset(vehicle, track);
      const absLatNorm = Math.abs(latAfter) / Math.max(1, halfW);

      if (absLatNorm > maxLatLeash && tick > 90) {
        reward -= 80;
        break;
      }
      if (staleTicks > maxStaleTicks && tick > 130) {
        reward -= 60;
        break;
      }
      if (
        bestCheckpointsMs &&
        session.nextCheckpointIndex < bestCheckpointsMs.length &&
        session.elapsedMs > bestCheckpointsMs[session.nextCheckpointIndex] * splitRatioLimit + splitPaddingMs
      ) {
        reward -= 50;
        break;
      }
      if (vehicle.y < track.bounds.minY - 22) {
        reward -= 100;
        break;
      }
    }
  }

  return {
    reward,
    finished,
    timeMs: finished ? Math.round(session.elapsedMs) : Math.round(totalTicks * dt * 1000),
    maxProgress,
    checkpointsPassed: session.nextCheckpointIndex,
    totalCheckpoints: session.totalCheckpoints,
    maxSpeed: session.maxSpeed,
    maxBackwardSpeed: session.maxBackwardSpeed,
    usedFrenzy: session.usedFrenzy,
    offTrackTicks,
    tippedOver: vehicle.tippedOver,
    totalTicks,
    checkpointsMs,
    tickMasks,
    trajectory,
  };
}

export function computeTrainingMaxTicks(trainer: TrainerState): number {
  if (trainer.bestTimeMs !== null) {
    const padFactor = trainer.modelId === 'shadow-v.1.0' ? 1.25 : 1.15;
    return Math.min(3400, Math.max(900, Math.ceil((trainer.bestTimeMs / 1000) * 60 * padFactor) + 90));
  }
  return trainer.bestProgress < 0.25
    ? 1200
    : trainer.bestProgress < 0.65
      ? 2100
      : 3200;
}

export function computeShadowCorridorRelax(trainer: TrainerState): number {
  if (
    trainer.modelId !== 'shadow-v.1.0' ||
    trainer.bestTimeMs === null ||
    !trainer.shadowCorridor ||
    trainer.shadowCorridor.length < 2
  ) {
    return 1.0;
  }
  const wrTimeMs = trainer.shadowCorridor[trainer.shadowCorridor.length - 1].t * 1000;
  if (wrTimeMs > 0 && trainer.bestTimeMs <= wrTimeMs * 1.04) {
    return 0.55;
  }
  return 1.0;
}

export interface NesCandidateEval {
  reward: number;
  rollout: RolloutResult;
  theta: Float32Array;
  branchLabel: string;
}

export interface GenerationBatchPlan {
  mainCount: number;
  branchCount: number;
  branchLabel: string;
  mainTheta: Float32Array;
  mainSigma: number;
  branchTheta?: Float32Array;
  branchSigma: number;
}

function spawnExploratoryBranch(trainer: TrainerState) {
  const rng = { s: (trainer.rngState ^ (trainer.branchIndex * 7919)) | 1 };
  const fresh = createInitialWeights(rng.s, trainer.policyMode, trainer.modelId);
  for (let i = 0; i < PARAM_COUNT; i++) {
    fresh[i] += nextGaussian(rng) * 0.14;
  }
  trainer.rngState = rng.s;
  trainer.branchTheta = fresh;
  trainer.branchMomentum = new Float32Array(PARAM_COUNT);
  trainer.branchSigma = 0.28;
  trainer.branchBestReward = -Infinity;
  trainer.branchGens = 0;
}

export function prepareGenerationBatchPlan(
  trainer: TrainerState,
  pairsCount: number
): GenerationBatchPlan {
  // Keep all rollouts in the primary WR-corridor population for shadow-v.1.0
  // and standard single-population NES for ttimphul-v1.0 / ttimphul-v1.1.
  return {
    mainCount: pairsCount,
    branchCount: 0,
    branchLabel: 'Primary',
    mainTheta: new Float32Array(trainer.theta),
    mainSigma: trainer.sigma,
    branchSigma: trainer.sigma,
  };
}

export function generateNesPairNoises(
  trainer: TrainerState,
  pairsCount: number
): Float32Array[] {
  const noises: Float32Array[] = [];
  const rng = { s: trainer.rngState };
  for (let p = 0; p < pairsCount; p++) {
    const eps = new Float32Array(PARAM_COUNT);
    for (let i = 0; i < PARAM_COUNT; i++) {
      eps[i] = nextGaussian(rng);
    }
    noises.push(eps);
  }
  trainer.rngState = rng.s;
  return noises;
}

function attemptBucketKey(r: RolloutResult): string {
  const offTrackPct = Math.round((r.offTrackTicks / Math.max(1, r.totalTicks)) * 100);
  if (r.finished) {
    return `F_${Math.round(r.timeMs / 350)}_${Math.round(offTrackPct / 8)}`;
  }
  return `U_${r.checkpointsPassed}_${Math.round(offTrackPct / 12)}`;
}

function isAttemptPreferred(a: RolloutResult, b: TrainingAttempt): boolean {
  if (a.finished !== b.finished) return a.finished;
  if (a.finished && b.finished) return a.timeMs < b.timeMs;
  if (a.checkpointsPassed !== b.checkpointsPassed) {
    return a.checkpointsPassed > b.checkpointsPassed;
  }
  return a.reward > b.reward;
}

function recordAttemptIfDistinct(
  trainer: TrainerState,
  track: TrackData,
  cand: NesCandidateEval
) {
  const r = cand.rollout;
  if (r.tippedOver && !r.finished) return;

  const isMilestone =
    r.finished ||
    r.checkpointsPassed >= Math.max(1, Math.floor(r.totalCheckpoints * 0.4)) ||
    trainer.attempts.length < 3;
  if (!isMilestone) return;

  const offTrackPct = Math.round((r.offTrackTicks / Math.max(1, r.totalTicks)) * 100);
  const bucket = attemptBucketKey(r);
  const existingIdx = trainer.attempts.findIndex(
    (a) =>
      (a.finished
        ? `F_${Math.round(a.timeMs / 350)}_${Math.round(a.offTrackPct / 8)}`
        : `U_${a.checkpointsPassed}_${Math.round(a.offTrackPct / 12)}`) === bucket
  );

  if (existingIdx >= 0 && !isAttemptPreferred(r, trainer.attempts[existingIdx])) {
    return;
  }

  // Ensure archived attempts have a 3D racing-line preview trajectory
  let trajectory = r.trajectory;
  if (!trajectory) {
    const traceRollout = evaluatePolicyRollout(cand.theta, track, trainer.policyMode, {
      maxTicks: r.finished ? Math.max(r.totalTicks + 60, 600) : 3400,
      earlyStop: false,
      recordTrajectory: true,
      modelId: trainer.modelId,
    });
    trajectory = traceRollout.trajectory;
  }

  const entry: TrainingAttempt = {
    id: `att_${trainer.generation + 1}_${cand.branchLabel.replace(/\s+/g, '')}_${Math.round(r.timeMs)}_${offTrackPct}`,
    generation: trainer.generation + 1,
    modelId: trainer.modelId,
    branchLabel: cand.branchLabel,
    timeMs: r.timeMs,
    finished: r.finished,
    checkpointsPassed: r.checkpointsPassed,
    totalCheckpoints: r.totalCheckpoints,
    maxProgress: r.maxProgress,
    maxSpeed: r.maxSpeed,
    offTrackPct,
    reward: Math.round(r.reward),
    theta: new Float32Array(cand.theta),
    trajectory,
  };

  if (existingIdx >= 0) {
    trainer.attempts[existingIdx] = entry;
  } else {
    trainer.attempts.push(entry);
  }

  trainer.attempts.sort((a, b) => {
    if (a.finished !== b.finished) return a.finished ? -1 : 1;
    if (a.finished && b.finished) {
      if (a.timeMs !== b.timeMs) return a.timeMs - b.timeMs;
    }
    if (a.checkpointsPassed !== b.checkpointsPassed) {
      return b.checkpointsPassed - a.checkpointsPassed;
    }
    return b.reward - a.reward;
  });

  if (trainer.attempts.length > 16) {
    trainer.attempts.length = 16;
  }
}

function applyNesSubsetStep(
  theta: Float32Array,
  momentum: Float32Array,
  sigma: number,
  learningRate: number,
  noises: Float32Array[],
  rollouts: Array<{ plus: RolloutResult; minus: RolloutResult; candPlus: Float32Array; candMinus: Float32Array }>,
  eliteBlendWeight: number,
  anchorRewardFloor: number
): NesCandidateEval {
  const pairLen = rollouts.length;
  const totalRollouts = pairLen * 2;
  const rewards = new Float32Array(totalRollouts);
  const cands: Array<{ reward: number; rollout: RolloutResult; theta: Float32Array }> = [];

  for (let p = 0; p < pairLen; p++) {
    const { plus, minus, candPlus, candMinus } = rollouts[p];
    rewards[p * 2] = plus.reward;
    rewards[p * 2 + 1] = minus.reward;
    cands.push({ reward: plus.reward, rollout: plus, theta: candPlus });
    cands.push({ reward: minus.reward, rollout: minus, theta: candMinus });
  }

  const indices = Array.from({ length: totalRollouts }, (_, i) => i);
  indices.sort((a, b) => rewards[a] - rewards[b]);
  const shaped = new Float32Array(totalRollouts);
  for (let rank = 0; rank < totalRollouts; rank++) {
    shaped[indices[rank]] = rank / (totalRollouts - 1) - 0.5;
  }

  const grad = new Float32Array(PARAM_COUNT);
  for (let p = 0; p < pairLen; p++) {
    const advDiff = shaped[p * 2] - shaped[p * 2 + 1];
    const eps = noises[p];
    for (let i = 0; i < PARAM_COUNT; i++) {
      grad[i] += advDiff * eps[i];
    }
  }

  let gradNormSq = 0;
  for (let i = 0; i < PARAM_COUNT; i++) {
    grad[i] /= totalRollouts * sigma;
    gradNormSq += grad[i] * grad[i];
  }
  const gradNorm = Math.sqrt(gradNormSq) || 1;
  const stepScale = learningRate / Math.max(1, gradNorm);
  const genElite = cands[indices[indices.length - 1]];
  const keepWeight = 1 - eliteBlendWeight;

  for (let i = 0; i < PARAM_COUNT; i++) {
    momentum[i] = 0.72 * momentum[i] + stepScale * grad[i];
    theta[i] += momentum[i];
    if (genElite.reward > anchorRewardFloor) {
      theta[i] = keepWeight * theta[i] + eliteBlendWeight * genElite.theta[i];
    }
    theta[i] *= 0.9985;
  }

  return {
    reward: genElite.reward,
    rollout: genElite.rollout,
    theta: genElite.theta,
    branchLabel: 'Primary',
  };
}

export function applyNesGenerationUpdate(
  trainer: TrainerState,
  track: TrackData,
  pairsCount: number,
  noises: Float32Array[],
  pairRollouts: Array<{ plus: RolloutResult; minus: RolloutResult; candPlus: Float32Array; candMinus: Float32Array }>,
  recordCenterTrajectory: boolean = false,
  plan?: GenerationBatchPlan
): { stats: GenerationStats; bestRollout: RolloutResult } {
  const isShadow = trainer.modelId === 'shadow-v.1.0';
  const mainCount = plan ? plan.mainCount : pairsCount;
  const branchCount = plan ? plan.branchCount : 0;
  const branchLabel = plan ? plan.branchLabel : 'Branch #1';

  const totalRollouts = pairsCount * 2;
  let finishCount = 0;
  let rewardSum = 0;
  const candidates: NesCandidateEval[] = [];

  for (let p = 0; p < pairsCount; p++) {
    const { plus: rPlus, minus: rMinus, candPlus, candMinus } = pairRollouts[p];
    rewardSum += rPlus.reward + rMinus.reward;
    if (rPlus.finished) finishCount++;
    if (rMinus.finished) finishCount++;
    const label = p < mainCount ? 'Primary' : branchLabel;
    candidates.push({ reward: rPlus.reward, rollout: rPlus, theta: candPlus, branchLabel: label });
    candidates.push({ reward: rMinus.reward, rollout: rMinus, theta: candMinus, branchLabel: label });
  }

  const hasFinished = trainer.bestTimeMs !== null;
  applyNesSubsetStep(
    trainer.theta,
    trainer.momentum,
    trainer.sigma,
    trainer.learningRate,
    noises.slice(0, mainCount),
    pairRollouts.slice(0, mainCount),
    isShadow && hasFinished ? 0.08 : 0.15,
    trainer.bestReward * 0.85
  );

  const corridorRelax = computeShadowCorridorRelax(trainer);
  const centerRollout = evaluatePolicyRollout(trainer.theta, track, trainer.policyMode, {
    maxTicks: trainer.bestTimeMs !== null ? computeTrainingMaxTicks(trainer) + 120 : 3400,
    earlyStop: true,
    recordTrajectory: recordCenterTrajectory,
    modelId: trainer.modelId,
    shadowCorridor: trainer.shadowCorridor,
    corridorRelax,
  });
  candidates.push({
    reward: centerRollout.reward,
    rollout: centerRollout,
    theta: new Float32Array(trainer.theta),
    branchLabel: 'Primary',
  });

  if (branchCount > 0 && trainer.branchTheta && trainer.branchMomentum) {
    const branchElite = applyNesSubsetStep(
      trainer.branchTheta,
      trainer.branchMomentum,
      trainer.branchSigma ?? 0.26,
      trainer.learningRate,
      noises.slice(mainCount),
      pairRollouts.slice(mainCount),
      0.12,
      (trainer.branchBestReward ?? -Infinity) * 0.85
    );
    const branchCenter = evaluatePolicyRollout(trainer.branchTheta, track, trainer.policyMode, {
      maxTicks: 3400,
      earlyStop: true,
      recordTrajectory: false,
      modelId: trainer.modelId,
      shadowCorridor: trainer.shadowCorridor,
      corridorRelax,
    });
    candidates.push({
      reward: branchCenter.reward,
      rollout: branchCenter,
      theta: new Float32Array(trainer.branchTheta),
      branchLabel,
    });

    trainer.branchBestReward = Math.max(
      trainer.branchBestReward ?? -Infinity,
      branchElite.reward,
      branchCenter.reward
    );
    trainer.branchGens = (trainer.branchGens ?? 0) + 1;
    trainer.branchSigma = Math.max(0.14, (trainer.branchSigma ?? 0.26) * 0.97);
  }

  let improved = false;
  let bestCand = candidates[0];
  let bestFinishedCand: NesCandidateEval | null = null;
  for (const c of candidates) {
    if (c.reward > bestCand.reward) bestCand = c;
    if (
      c.rollout.finished &&
      (!bestFinishedCand || c.rollout.timeMs < bestFinishedCand.rollout.timeMs)
    ) {
      bestFinishedCand = c;
    }
  }

  for (const cand of candidates) {
    const r = cand.rollout;
    const isNewFinishBest =
      r.finished &&
      (trainer.bestTimeMs === null || r.timeMs < trainer.bestTimeMs);
    const isNewRewardBest =
      r.reward > trainer.bestReward &&
      (trainer.bestTimeMs === null || r.finished);

    if (isNewFinishBest || isNewRewardBest) {
      trainer.bestTheta = new Float32Array(cand.theta);
      trainer.bestReward = Math.max(trainer.bestReward, r.reward);
      if (r.finished) {
        if (trainer.bestTimeMs === null || r.timeMs < trainer.bestTimeMs) {
          trainer.bestTimeMs = r.timeMs;
          trainer.bestCheckpointsMs = r.checkpointsMs;
        }
      }
      trainer.bestProgress = Math.max(trainer.bestProgress, r.maxProgress);
      trainer.bestSpeed = Math.max(trainer.bestSpeed, r.maxSpeed);
      improved = true;
    }
  }

  // Archive top/distinct attempts for Attempt Browser inspection
  recordAttemptIfDistinct(trainer, track, bestCand);
  if (bestFinishedCand && bestFinishedCand !== bestCand) {
    recordAttemptIfDistinct(trainer, track, bestFinishedCand);
  }
  if (branchCount > 0) {
    let bestBranchCand: NesCandidateEval | null = null;
    for (const c of candidates) {
      if (c.branchLabel !== 'Primary' && (!bestBranchCand || c.reward > bestBranchCand.reward)) {
        bestBranchCand = c;
      }
    }
    if (bestBranchCand) {
      recordAttemptIfDistinct(trainer, track, bestBranchCand);
    }
  }

  const centerThresh = isShadow ? 120 : 350;
  if (centerRollout.reward < trainer.bestReward - centerThresh) {
    const anchorPull = isShadow && trainer.bestTimeMs !== null ? 0.35 : 0.55;
    for (let i = 0; i < PARAM_COUNT; i++) {
      trainer.theta[i] = anchorPull * trainer.bestTheta[i] + (1 - anchorPull) * trainer.theta[i];
    }
  }

  let stagnantGens = 0;
  if (!improved) {
    for (let k = trainer.history.length - 1; k >= 0; k--) {
      if (trainer.history[k].improved) break;
      stagnantGens++;
    }
  }

  // If exploration stalls on a checkpoint before finishing, re-center on bestTheta & nudge sigma
  if (trainer.bestTimeMs === null && stagnantGens >= 15 && stagnantGens % 15 === 0) {
    trainer.theta.set(trainer.bestTheta);
    trainer.momentum.fill(0);
    trainer.sigma = Math.max(trainer.sigma, 0.22);
  }

  // Rotate exploratory branch if ever active
  if (isShadow && branchCount > 0 && ((trainer.branchGens ?? 0) >= 24 || stagnantGens >= 20)) {
    trainer.branchIndex += 1;
    spawnExploratoryBranch(trainer);
  }

  trainer.generation += 1;
  if (trainer.bestTimeMs !== null) {
    if (isShadow) {
      trainer.sigma = Math.max(0.08, trainer.sigma * 0.975);
      trainer.learningRate = Math.max(0.04, trainer.learningRate * 0.99);
    } else {
      trainer.sigma = Math.max(0.06, trainer.sigma * 0.96);
      trainer.learningRate = Math.max(0.04, trainer.learningRate * 0.985);
    }
  } else {
    trainer.sigma = Math.max(0.14, trainer.sigma * 0.992);
  }

  const stats: GenerationStats = {
    generation: trainer.generation,
    meanReward: Math.round(rewardSum / totalRollouts),
    bestReward: Math.round(Math.max(trainer.bestReward, bestCand.reward)),
    bestTimeMs: trainer.bestTimeMs,
    bestProgress: trainer.bestProgress,
    finishRate: finishCount / totalRollouts,
    bestSpeed: trainer.bestSpeed,
    sigma: trainer.sigma,
    improved,
  };

  trainer.history.push(stats);
  return { stats, bestRollout: bestCand.rollout };
}

/**
 * Elite-Anchored Natural Evolution Strategies (NES):
 * Combines rank-normalized antithetic policy gradient with momentum and
 * elite anchoring.
 */
export function stepTrainerGeneration(
  trainer: TrainerState,
  track: TrackData,
  pairsCount: number = 12
): { stats: GenerationStats; bestRollout: RolloutResult } {
  const plan = prepareGenerationBatchPlan(trainer, pairsCount);
  const maxTicks = computeTrainingMaxTicks(trainer);
  const corridorRelax = computeShadowCorridorRelax(trainer);
  const noises = generateNesPairNoises(trainer, pairsCount);
  const pairRollouts: Array<{
    plus: RolloutResult;
    minus: RolloutResult;
    candPlus: Float32Array;
    candMinus: Float32Array;
  }> = [];

  for (let p = 0; p < pairsCount; p++) {
    const isBranch = p >= plan.mainCount && plan.branchTheta !== undefined;
    const baseTheta = isBranch ? plan.branchTheta! : plan.mainTheta;
    const sigma = isBranch ? plan.branchSigma : plan.mainSigma;
    const eps = noises[p];
    const candPlus = new Float32Array(PARAM_COUNT);
    const candMinus = new Float32Array(PARAM_COUNT);
    for (let i = 0; i < PARAM_COUNT; i++) {
      candPlus[i] = baseTheta[i] + sigma * eps[i];
      candMinus[i] = baseTheta[i] - sigma * eps[i];
    }

    const plus = evaluatePolicyRollout(candPlus, track, trainer.policyMode, {
      maxTicks,
      earlyStop: true,
      bestCheckpointsMs: isBranch ? undefined : trainer.bestCheckpointsMs,
      modelId: trainer.modelId,
      shadowCorridor: trainer.shadowCorridor,
      corridorRelax,
    });
    const minus = evaluatePolicyRollout(candMinus, track, trainer.policyMode, {
      maxTicks,
      earlyStop: true,
      bestCheckpointsMs: isBranch ? undefined : trainer.bestCheckpointsMs,
      modelId: trainer.modelId,
      shadowCorridor: trainer.shadowCorridor,
      corridorRelax,
    });
    pairRollouts.push({ plus, minus, candPlus, candMinus });
  }

  return applyNesGenerationUpdate(
    trainer,
    track,
    pairsCount,
    noises,
    pairRollouts,
    false,
    plan
  );
}

export function recordThetaRun(
  theta: Float32Array,
  track: TrackData,
  policyMode: PolicyMode,
  generation: number,
  modelId: RLModelId = 'ttimphul-v1.0',
  shadowCorridor?: readonly ShadowCorridorPoint[]
): { run: RecordedKeyRun; rollout: RolloutResult } {
  const rollout = evaluatePolicyRollout(theta, track, policyMode, {
    maxTicks: 4800,
    recordKeys: true,
    recordTrajectory: true,
    earlyStop: false,
    modelId,
    shadowCorridor,
  });

  const run = buildRecordedKeyRun({
    track,
    policyMode,
    generation,
    timeMs: rollout.timeMs,
    checkpointsMs: rollout.checkpointsMs,
    maxSpeed: rollout.maxSpeed,
    maxBackwardSpeed: rollout.maxBackwardSpeed,
    usedFrenzy: rollout.usedFrenzy,
    tickMasks: rollout.tickMasks ?? [],
  });

  return { run, rollout };
}

export function recordPolicyRun(
  trainer: TrainerState,
  track: TrackData
): { run: RecordedKeyRun; rollout: RolloutResult } {
  return recordThetaRun(
    trainer.bestTheta,
    track,
    trainer.policyMode,
    trainer.generation,
    trainer.modelId,
    trainer.shadowCorridor
  );
}

export function buildShadowCorridor(
  ghost: { frames: Array<{ t: number; x: number; z: number; yaw: number }> }
): ShadowCorridorPoint[] {
  if (!ghost || ghost.frames.length < 2) return [];
  const frames = ghost.frames;
  const maxPoints = 220;
  const step = Math.max(1, Math.floor(frames.length / maxPoints));
  const corridor: ShadowCorridorPoint[] = [];
  let cumDist = 0;

  for (let i = 0; i < frames.length; i += step) {
    const f = frames[i];
    const prev = corridor.length > 0 ? corridor[corridor.length - 1] : null;
    if (prev) {
      const dx = f.x - prev.x;
      const dz = f.z - prev.z;
      const seg = Math.hypot(dx, dz);
      const dt = Math.max(0.01, f.t - prev.t);
      cumDist += seg;
      corridor.push({
        x: f.x,
        z: f.z,
        t: f.t,
        yaw: f.yaw,
        speed: seg / dt,
        cumDist,
      });
    } else {
      corridor.push({
        x: f.x,
        z: f.z,
        t: f.t,
        yaw: f.yaw,
        speed: 0,
        cumDist: 0,
      });
    }
  }

  const last = frames[frames.length - 1];
  const tail = corridor[corridor.length - 1];
  if (tail && (tail.x !== last.x || tail.z !== last.z)) {
    const seg = Math.hypot(last.x - tail.x, last.z - tail.z);
    const dt = Math.max(0.01, last.t - tail.t);
    cumDist += seg;
    corridor.push({
      x: last.x,
      z: last.z,
      t: last.t,
      yaw: last.yaw,
      speed: seg / dt,
      cumDist,
    });
  }

  return corridor;
}

/**
 * Warms up shadow-v.1.0 policy weights via full Residual MLP behavioral cloning
 * over real ghost kinematics & checkpoint progression, and initializes the WR corridor.
 */
export function warmupShadowPolicyFromGhost(
  trainer: TrainerState,
  track: TrackData,
  ghost: { frames: Array<{ t: number; x: number; y?: number; z: number; yaw: number; steerAngle: number; keys?: number; frenzyMode?: boolean }> }
): void {
  if (!ghost || ghost.frames.length < 5) return;

  trainer.shadowCorridor = buildShadowCorridor(ghost);
  const frames = ghost.frames;
  const stepSize = Math.max(1, Math.floor(frames.length / 240));
  const session = createRaceSession(track);
  let prevSimVeh = createInitialVehicleState(track);
  const samples: Array<{ obs: Float32Array; target: [number, number, number, number] }> = [];

  // Reconstruct true ghost kinematics, gear, surface, and checkpoint index along timeline
  for (let f = 0; f < frames.length; f++) {
    const frame = frames[f];
    const prevFrame = f > 0 ? frames[f - 1] : frame;
    const nextFrame = f < frames.length - 1 ? frames[f + 1] : frame;
    const dtSpan = Math.max(0.01, nextFrame.t - prevFrame.t);

    const vx = (nextFrame.x - prevFrame.x) / dtSpan;
    const vz = (nextFrame.z - prevFrame.z) / dtSpan;
    const fx = -Math.sin(frame.yaw);
    const fz = -Math.cos(frame.yaw);
    const rx = Math.cos(frame.yaw);
    const rz = -Math.sin(frame.yaw);

    const fwdSpeed = vx * fx + vz * fz;
    const latSpeed = vx * rx + vz * rz;

    let yawDiff = nextFrame.yaw - prevFrame.yaw;
    while (yawDiff > Math.PI) yawDiff -= Math.PI * 2;
    while (yawDiff < -Math.PI) yawDiff += Math.PI * 2;
    const angVelY = yawDiff / dtSpan;

    const q = sampleTrackAt(track, frame.x, frame.z, prevSimVeh.nearestSampleIndex);
    let gear = 1;
    for (let g = 1; g < PHYSICS_CONSTANTS.MAX_GEAR; g++) {
      if (fwdSpeed >= GEAR_UPSHIFT_SPEEDS[g]) gear = g + 1;
    }

    const curVeh = createInitialVehicleState(track);
    curVeh.x = frame.x;
    curVeh.y = frame.y ?? q.groundY;
    curVeh.z = frame.z;
    curVeh.vx = vx;
    curVeh.vz = vz;
    curVeh.yaw = frame.yaw;
    curVeh.steerAngle = frame.steerAngle || 0;
    curVeh.angularVelY = angVelY;
    curVeh.forwardSpeed = fwdSpeed;
    curVeh.backwardSpeed = Math.max(0, -fwdSpeed);
    curVeh.lateralSpeed = latSpeed;
    curVeh.totalSpeed = Math.hypot(vx, vz);
    curVeh.gear = gear;
    curVeh.surface = q.surface;
    curVeh.onTrack = q.onTrack;
    curVeh.nearestSampleIndex = q.nearestSampleIndex;
    curVeh.progress = q.nearestProgress;
    curVeh.frenzyMode = !!frame.frenzyMode;

    if (f > 0) {
      updateRaceSession(
        session,
        track,
        prevSimVeh,
        curVeh,
        Math.max(0.005, frame.t - prevFrame.t),
        { throttle: true, reverse: false, left: false, right: false, handbrake: false }
      );
    }
    prevSimVeh = curVeh;

    if (f % stepSize === 0 || f === frames.length - 1) {
      const obs = new Float32Array(OBS_DIM);
      extractObservation(
        curVeh,
        track,
        obs,
        trainer.policyMode === 'frenzy',
        q.lateralOffset,
        session.nextCheckpointIndex,
        true,
        'shadow-v.1.0'
      );

      let targetThrottle = 1.0;
      let targetSteer = clamp((frame.steerAngle || 0) / 0.42, -1, 1);
      let targetHandbrake = -0.7;
      let targetReverse = -0.8;

      if (frame.keys !== undefined) {
        const k = frame.keys;
        targetThrottle = (k & 1) ? 1.1 : (k & 2) ? -0.9 : 0.1;
        targetReverse = (k & 2) ? 1.0 : -0.8;
        const kSteer = ((k & 8) ? 1 : 0) - ((k & 4) ? 1 : 0);
        targetSteer = kSteer !== 0 ? kSteer * 0.9 : clamp((frame.steerAngle || 0) / 0.42, -0.25, 0.25);
        targetHandbrake = (k & 16) ? 1.0 : -0.7;
      } else if (trainer.policyMode === 'frenzy' && frame.frenzyMode) {
        targetThrottle = -0.8;
        targetReverse = 1.0;
      }

      samples.push({
        obs,
        target: [targetThrottle, targetSteer, targetHandbrake, targetReverse],
      });
    }
  }

  if (samples.length === 0) return;

  // Full Residual MLP Backpropagation over W1, b1, W2, Wskip, b2
  const b1Offset = W1_SIZE;
  const w2Offset = b1Offset + B1_SIZE;
  const wSkipOffset = w2Offset + W2_SIZE;
  const b2Offset = wSkipOffset + WSKIP_SIZE;

  const hidden = new Float32Array(HIDDEN_DIM);
  const logits = new Float32Array(ACT_DIM);
  const dOut = new Float32Array(ACT_DIM);
  const dHidden = new Float32Array(HIDDEN_DIM);
  const lr = 0.014;

  for (let epoch = 0; epoch < 26; epoch++) {
    const epochLr = lr * (1 - epoch * 0.022);
    for (let s = 0; s < samples.length; s++) {
      const { obs, target } = samples[s];

      for (let h = 0; h < HIDDEN_DIM; h++) {
        let sum = trainer.theta[b1Offset + h];
        const row = h * OBS_DIM;
        for (let i = 0; i < OBS_DIM; i++) {
          sum += trainer.theta[row + i] * obs[i];
        }
        hidden[h] = Math.tanh(sum);
      }

      for (let a = 0; a < ACT_DIM; a++) {
        let sum = trainer.theta[b2Offset + a];
        const rowH = w2Offset + a * HIDDEN_DIM;
        for (let h = 0; h < HIDDEN_DIM; h++) {
          sum += trainer.theta[rowH + h] * hidden[h];
        }
        const rowS = wSkipOffset + a * OBS_DIM;
        for (let i = 0; i < OBS_DIM; i++) {
          sum += trainer.theta[rowS + i] * obs[i];
        }
        logits[a] = sum;
        dOut[a] = clamp(logits[a] - target[a], -1.2, 1.2);
      }

      for (let h = 0; h < HIDDEN_DIM; h++) {
        let gradH = 0;
        for (let a = 0; a < ACT_DIM; a++) {
          gradH += dOut[a] * trainer.theta[w2Offset + a * HIDDEN_DIM + h];
        }
        dHidden[h] = gradH * (1 - hidden[h] * hidden[h]);
      }

      for (let a = 0; a < ACT_DIM; a++) {
        const g = dOut[a];
        trainer.theta[b2Offset + a] -= epochLr * g * 0.35;
        const rowH = w2Offset + a * HIDDEN_DIM;
        for (let h = 0; h < HIDDEN_DIM; h++) {
          trainer.theta[rowH + h] -= epochLr * g * hidden[h];
        }
        const rowS = wSkipOffset + a * OBS_DIM;
        for (let i = 0; i < OBS_DIM; i++) {
          trainer.theta[rowS + i] -= epochLr * g * obs[i] * 0.45;
        }
      }

      for (let h = 0; h < HIDDEN_DIM; h++) {
        const dh = dHidden[h];
        trainer.theta[b1Offset + h] -= epochLr * dh * 0.35;
        const row = h * OBS_DIM;
        for (let i = 0; i < OBS_DIM; i++) {
          trainer.theta[row + i] -= epochLr * dh * obs[i] * 0.4;
        }
      }
    }
  }

  trainer.bestTheta.set(trainer.theta);
  trainer.bestReward = -Infinity;
  trainer.bestTimeMs = null;
  trainer.bestProgress = 0;
  trainer.bestSpeed = 0;
  trainer.sigma = 0.16;

  const evalRollout = evaluatePolicyRollout(trainer.theta, track, trainer.policyMode, {
    maxTicks: 3400,
    earlyStop: true,
    modelId: 'shadow-v.1.0',
    shadowCorridor: trainer.shadowCorridor,
  });
  if (evalRollout.finished) {
    trainer.bestTimeMs = evalRollout.timeMs;
    trainer.bestCheckpointsMs = evalRollout.checkpointsMs;
  }
  trainer.bestProgress = Math.max(trainer.bestProgress, evalRollout.maxProgress);
  trainer.bestSpeed = Math.max(trainer.bestSpeed, evalRollout.maxSpeed);
  trainer.bestReward = Math.max(trainer.bestReward, evalRollout.reward);
}


