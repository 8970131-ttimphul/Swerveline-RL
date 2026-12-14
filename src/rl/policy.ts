import {
  createInitialVehicleState,
  PHYSICS_CONSTANTS,
  stepVehiclePhysics,
} from '../sim/physics';
import { createRaceSession, encodeControlInput, updateRaceSession } from '../sim/raceSession';
import type { ControlInput, TrackData, VehicleState } from '../sim/types';
import {
  extractObservation,
  getActiveTargetGate,
  OBS_DIM,
  type SensorSnapshot,
} from './observations';
import { buildRecordedKeyRun, type RecordedKeyRun } from './keyRecorder';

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

export interface TrainerState {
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

export function createInitialWeights(seedNum: number = 1337, mode: PolicyMode = 'standard'): Float32Array {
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
  seedNum: number = 202612
): TrainerState {
  const theta = createInitialWeights(seedNum, policyMode);
  return {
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

export function logitsToControlInput(logits: Float32Array): ControlInput {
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

  const left = steerLogit < -0.1;
  const right = steerLogit > 0.1;
  const handbrake = handbrakeLogit > 0.45;

  return { throttle, reverse, left, right, handbrake };
}

export function evaluateStepPolicy(
  theta: Float32Array,
  vehicle: VehicleState,
  track: TrackData,
  obsBuf: Float32Array,
  policyMode: PolicyMode,
  nextCheckpointIndex: number = 0
): { input: ControlInput; sensors: SensorSnapshot | null } {
  const sensors = extractObservation(
    vehicle,
    track,
    obsBuf,
    policyMode === 'frenzy',
    undefined,
    nextCheckpointIndex
  );
  const logits = forwardPolicy(theta, obsBuf);
  const input = logitsToControlInput(logits);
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
 * 1) Ordered checkpoints & lap completion time
 * 2) Surface-aware speed (no off-road penalty, slip moderation on dirt/ice)
 * 3) 7-speed gear momentum (upshift climb boost reward, downshift penalty)
 * 4) Anti-flip stability (roll warning + immediate flip-over abort)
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
  } = {}
): RolloutResult {
  const maxTicks = options.maxTicks ?? 3600;
  const earlyStop = options.earlyStop ?? true;
  const bestCheckpointsMs = options.bestCheckpointsMs;
  const dt = PHYSICS_CONSTANTS.FIXED_DT;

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
  let penalizedFlip = false;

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
      true
    );
    const logits = forwardPolicy(theta, obsBuf);
    const input = logitsToControlInput(logits);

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
      reward += 650;
      activeGate = getActiveTargetGate(track, session.nextCheckpointIndex);
      minDistToGate = Math.hypot(vehicle.x - activeGate.x, vehicle.z - activeGate.z);
      staleTicks = 0;
    } else {
      const distNow = Math.hypot(vehicle.x - activeGate.x, vehicle.z - activeGate.z);
      if (distNow < minDistToGate) {
        const closed = minDistToGate - distNow;
        reward += closed * 4.5;
        minDistToGate = distNow;
        staleTicks = 0;
      } else {
        staleTicks++;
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
          reward -= 18 + prevGear * 4;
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
      reward += 3200 + Math.max(0, 90 - finishSec) * 240;
      break;
    }

    if (earlyStop) {
      const halfW = track.samples[vehicle.nearestSampleIndex]?.halfWidth ?? 8;
      const latAfter = fastLateralOffset(vehicle, track);
      const absLatNorm = Math.abs(latAfter) / Math.max(1, halfW);

      // Wide 12x leash so deep cross-terrain hairpin cuts are never aborted
      if (absLatNorm > 12.0 && tick > 90) {
        reward -= 80;
        break;
      }
      if (staleTicks > 180 && tick > 130) {
        reward -= 60;
        break;
      }
      if (
        bestCheckpointsMs &&
        session.nextCheckpointIndex < bestCheckpointsMs.length &&
        session.elapsedMs > bestCheckpointsMs[session.nextCheckpointIndex] * 1.35 + 2500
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
    return Math.min(3200, Math.max(900, Math.ceil((trainer.bestTimeMs / 1000) * 60 * 1.15) + 90));
  }
  return trainer.bestProgress < 0.25
    ? 1200
    : trainer.bestProgress < 0.65
      ? 2100
      : 3200;
}

export interface NesCandidateEval {
  reward: number;
  rollout: RolloutResult;
  theta: Float32Array;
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

export function applyNesGenerationUpdate(
  trainer: TrainerState,
  track: TrackData,
  pairsCount: number,
  noises: Float32Array[],
  pairRollouts: Array<{ plus: RolloutResult; minus: RolloutResult; candPlus: Float32Array; candMinus: Float32Array }>,
  recordCenterTrajectory: boolean = false
): { stats: GenerationStats; bestRollout: RolloutResult } {
  const totalRollouts = pairsCount * 2;
  const sigma = trainer.sigma;
  const rewards = new Float32Array(totalRollouts);
  const candidates: NesCandidateEval[] = [];

  let finishCount = 0;
  let rewardSum = 0;

  for (let p = 0; p < pairsCount; p++) {
    const { plus: rPlus, minus: rMinus, candPlus, candMinus } = pairRollouts[p];
    rewards[p * 2] = rPlus.reward;
    rewards[p * 2 + 1] = rMinus.reward;
    rewardSum += rPlus.reward + rMinus.reward;
    if (rPlus.finished) finishCount++;
    if (rMinus.finished) finishCount++;
    candidates.push({ reward: rPlus.reward, rollout: rPlus, theta: candPlus });
    candidates.push({ reward: rMinus.reward, rollout: rMinus, theta: candMinus });
  }

  const indices = Array.from({ length: totalRollouts }, (_, i) => i);
  indices.sort((a, b) => rewards[a] - rewards[b]);
  const shaped = new Float32Array(totalRollouts);
  for (let rank = 0; rank < totalRollouts; rank++) {
    shaped[indices[rank]] = rank / (totalRollouts - 1) - 0.5;
  }

  const grad = new Float32Array(PARAM_COUNT);
  for (let p = 0; p < pairsCount; p++) {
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
  const stepScale = trainer.learningRate / Math.max(1, gradNorm);

  const eliteIdx = indices[indices.length - 1];
  const genElite = candidates[eliteIdx];

  for (let i = 0; i < PARAM_COUNT; i++) {
    trainer.momentum[i] = 0.72 * trainer.momentum[i] + stepScale * grad[i];
    trainer.theta[i] += trainer.momentum[i];
    if (genElite.reward > trainer.bestReward * 0.85) {
      trainer.theta[i] = 0.85 * trainer.theta[i] + 0.15 * genElite.theta[i];
    }
    trainer.theta[i] *= 0.9985;
  }

  const centerRollout = evaluatePolicyRollout(trainer.theta, track, trainer.policyMode, {
    maxTicks: trainer.bestTimeMs !== null ? computeTrainingMaxTicks(trainer) + 120 : 3400,
    earlyStop: true,
    recordTrajectory: recordCenterTrajectory,
  });
  candidates.push({
    reward: centerRollout.reward,
    rollout: centerRollout,
    theta: new Float32Array(trainer.theta),
  });

  let improved = false;
  let bestCand = candidates[0];
  for (const c of candidates) {
    if (c.reward > bestCand.reward) bestCand = c;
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

  if (centerRollout.reward < trainer.bestReward - 350) {
    for (let i = 0; i < PARAM_COUNT; i++) {
      trainer.theta[i] = 0.55 * trainer.bestTheta[i] + 0.45 * trainer.theta[i];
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

  trainer.generation += 1;
  if (trainer.bestTimeMs !== null) {
    trainer.sigma = Math.max(0.06, trainer.sigma * 0.96);
    trainer.learningRate = Math.max(0.04, trainer.learningRate * 0.985);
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
 * elite anchoring so Open-Line shortcuts discovered by exploration lock in cleanly.
 */
export function stepTrainerGeneration(
  trainer: TrainerState,
  track: TrackData,
  pairsCount: number = 12
): { stats: GenerationStats; bestRollout: RolloutResult } {
  const sigma = trainer.sigma;
  const maxTicks = computeTrainingMaxTicks(trainer);
  const noises = generateNesPairNoises(trainer, pairsCount);
  const pairRollouts: Array<{
    plus: RolloutResult;
    minus: RolloutResult;
    candPlus: Float32Array;
    candMinus: Float32Array;
  }> = [];

  for (let p = 0; p < pairsCount; p++) {
    const eps = noises[p];
    const candPlus = new Float32Array(PARAM_COUNT);
    const candMinus = new Float32Array(PARAM_COUNT);
    for (let i = 0; i < PARAM_COUNT; i++) {
      candPlus[i] = trainer.theta[i] + sigma * eps[i];
      candMinus[i] = trainer.theta[i] - sigma * eps[i];
    }

    const plus = evaluatePolicyRollout(candPlus, track, trainer.policyMode, {
      maxTicks,
      earlyStop: true,
      bestCheckpointsMs: trainer.bestCheckpointsMs,
    });
    const minus = evaluatePolicyRollout(candMinus, track, trainer.policyMode, {
      maxTicks,
      earlyStop: true,
      bestCheckpointsMs: trainer.bestCheckpointsMs,
    });
    pairRollouts.push({ plus, minus, candPlus, candMinus });
  }

  return applyNesGenerationUpdate(trainer, track, pairsCount, noises, pairRollouts, false);
}

export function recordPolicyRun(
  trainer: TrainerState,
  track: TrackData
): { run: RecordedKeyRun; rollout: RolloutResult } {
  const rollout = evaluatePolicyRollout(trainer.bestTheta, track, trainer.policyMode, {
    maxTicks: 4800,
    recordKeys: true,
    recordTrajectory: true,
    earlyStop: false,
  });

  const run = buildRecordedKeyRun({
    track,
    policyMode: trainer.policyMode,
    generation: trainer.generation,
    timeMs: rollout.timeMs,
    checkpointsMs: rollout.checkpointsMs,
    maxSpeed: rollout.maxSpeed,
    maxBackwardSpeed: rollout.maxBackwardSpeed,
    usedFrenzy: rollout.usedFrenzy,
    tickMasks: rollout.tickMasks ?? [],
  });

  return { run, rollout };
}
