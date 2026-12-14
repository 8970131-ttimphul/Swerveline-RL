import { createInitialVehicleState } from './physics';
import type {
  CheckpointGate,
  ControlInput,
  CountdownPhase,
  GhostFrame,
  GhostRecording,
  TrackData,
  VehicleState,
} from './types';

export const GHOST_KEY_BITS = {
  THROTTLE: 1 << 0,
  REVERSE: 1 << 1,
  LEFT: 1 << 2,
  RIGHT: 1 << 3,
  HANDBRAKE: 1 << 4,
} as const;

export function encodeControlInput(input: ControlInput): number {
  let mask = 0;
  if (input.throttle) mask |= GHOST_KEY_BITS.THROTTLE;
  if (input.reverse) mask |= GHOST_KEY_BITS.REVERSE;
  if (input.left) mask |= GHOST_KEY_BITS.LEFT;
  if (input.right) mask |= GHOST_KEY_BITS.RIGHT;
  if (input.handbrake) mask |= GHOST_KEY_BITS.HANDBRAKE;
  return mask;
}

export function decodeControlInput(mask: number): ControlInput {
  const safe = Number.isInteger(mask) ? mask & 31 : 0;
  return {
    throttle: (safe & GHOST_KEY_BITS.THROTTLE) !== 0,
    reverse: (safe & GHOST_KEY_BITS.REVERSE) !== 0,
    left: (safe & GHOST_KEY_BITS.LEFT) !== 0,
    right: (safe & GHOST_KEY_BITS.RIGHT) !== 0,
    handbrake: (safe & GHOST_KEY_BITS.HANDBRAKE) !== 0,
  };
}

export const COUNTDOWN_CONSTANTS = {
  STEP_MS: 800,
  TOTAL_MS: 2400,
  GO_BANNER_MS: 650,
} as const;

export interface CountdownState {
  remainingMs: number;
  goBannerMs: number;
  phase: CountdownPhase;
  active: boolean;
}

export function createCountdownState(): CountdownState {
  return {
    remainingMs: COUNTDOWN_CONSTANTS.TOTAL_MS,
    goBannerMs: 0,
    phase: 3,
    active: true,
  };
}

export interface CountdownStepResult {
  state: CountdownState;
  changedPhase: CountdownPhase;
}

export function stepCountdown(
  current: CountdownState,
  dtMs: number
): CountdownStepResult {
  const safeDt = Math.max(0, dtMs);
  if (current.active) {
    const nextRemaining = Math.max(0, current.remainingMs - safeDt);
    if (nextRemaining > 0) {
      const stepIdx = Math.min(
        3,
        Math.max(1, Math.ceil(nextRemaining / COUNTDOWN_CONSTANTS.STEP_MS))
      ) as 1 | 2 | 3;
      const changedPhase = stepIdx !== current.phase ? stepIdx : null;
      return {
        state: {
          remainingMs: nextRemaining,
          goBannerMs: 0,
          phase: stepIdx,
          active: true,
        },
        changedPhase,
      };
    }

    const overflowMs = Math.max(0, safeDt - current.remainingMs);
    const goBannerMs = Math.max(0, COUNTDOWN_CONSTANTS.GO_BANNER_MS - overflowMs);
    const phase: CountdownPhase = goBannerMs > 0 ? 'GO' : null;
    return {
      state: {
        remainingMs: 0,
        goBannerMs,
        phase,
        active: false,
      },
      changedPhase: 'GO',
    };
  }

  if (current.goBannerMs > 0) {
    const nextGo = Math.max(0, current.goBannerMs - safeDt);
    const nextPhase: CountdownPhase = nextGo > 0 ? 'GO' : null;
    return {
      state: {
        remainingMs: 0,
        goBannerMs: nextGo,
        phase: nextPhase,
        active: false,
      },
      changedPhase: null,
    };
  }

  return { state: current, changedPhase: null };
}

export interface RaceSessionState {
  status: 'racing' | 'finished';
  elapsedMs: number;
  nextCheckpointIndex: number;
  totalCheckpoints: number;
  lastPassedGate: CheckpointGate;
  usedFrenzy: boolean;
  maxSpeed: number;
  maxBackwardSpeed: number;
  recordedFrames: GhostFrame[];
  lastGhostSampleTime: number;
}

export function createRaceSession(track: TrackData): RaceSessionState {
  return {
    status: 'racing',
    elapsedMs: 0,
    nextCheckpointIndex: 0,
    totalCheckpoints: track.checkpoints.length,
    lastPassedGate: track.startGate,
    usedFrenzy: false,
    maxSpeed: 0,
    maxBackwardSpeed: 0,
    recordedFrames: [],
    lastGhostSampleTime: -1,
  };
}

/**
 * Checks whether segment [prevPos -> curPos] crossed a checkpoint or finish gate plane
 * within its lateral width (generous forgiveness so clipping gate posts counts!).
 */
function didCrossGate(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  gate: CheckpointGate
): boolean {
  const prevDistAlong = (px - gate.x) * gate.tx + (pz - gate.z) * gate.tz;
  const curDistAlong = (cx - gate.x) * gate.tx + (cz - gate.z) * gate.tz;

  // Crossed forward or backward across gate plane, or currently inside tight trigger cylinder
  const crossedPlane =
    (prevDistAlong <= 0 && curDistAlong >= 0) ||
    (prevDistAlong >= 0 && curDistAlong <= 0);

  const midX = (px + cx) * 0.5;
  const midY = (py + cy) * 0.5;
  const midZ = (pz + cz) * 0.5;
  const lateral = Math.abs((midX - gate.x) * gate.rx + (midZ - gate.z) * gate.rz);
  const vertDiff = Math.abs(midY - gate.y);

  if (crossedPlane && lateral <= gate.halfWidth + 2.8 && vertDiff <= 10.0) {
    return true;
  }

  // Also allow close proximity pass
  const distSq = (cx - gate.x) ** 2 + (cz - gate.z) ** 2;
  return (
    distSq <= (gate.halfWidth + 2.0) ** 2 &&
    Math.abs(cy - gate.y) <= 8.5
  );
}

export interface SessionStepResult {
  checkpointPassed: number | null;
  finished: boolean;
}

export function updateRaceSession(
  session: RaceSessionState,
  track: TrackData,
  prevVehicle: VehicleState,
  curVehicle: VehicleState,
  dt: number,
  input?: ControlInput
): SessionStepResult {
  if (session.status !== 'racing') {
    return { checkpointPassed: null, finished: false };
  }

  session.elapsedMs += dt * 1000;
  if (curVehicle.frenzyMode) session.usedFrenzy = true;
  if (curVehicle.totalSpeed > session.maxSpeed) {
    session.maxSpeed = curVehicle.totalSpeed;
  }
  if (curVehicle.backwardSpeed > session.maxBackwardSpeed) {
    session.maxBackwardSpeed = curVehicle.backwardSpeed;
  }

  const encodedKeys = input ? encodeControlInput(input) : undefined;

  // Record ghost frame at 20 Hz
  const tSec = session.elapsedMs / 1000;
  if (tSec - session.lastGhostSampleTime >= 0.05) {
    session.lastGhostSampleTime = tSec;
    const frame: GhostFrame = {
      t: tSec,
      x: curVehicle.x,
      y: curVehicle.y,
      z: curVehicle.z,
      yaw: curVehicle.yaw,
      pitch: curVehicle.pitch,
      roll: curVehicle.roll,
      steerAngle: curVehicle.steerAngle,
      frenzyMode: curVehicle.frenzyMode,
    };
    if (encodedKeys !== undefined) {
      frame.keys = encodedKeys;
    }
    session.recordedFrames.push(frame);
  }

  let checkpointPassed: number | null = null;

  // Ordered checkpoints
  if (session.nextCheckpointIndex < track.checkpoints.length) {
    const gate = track.checkpoints[session.nextCheckpointIndex];
    if (
      didCrossGate(
        prevVehicle.x,
        prevVehicle.y,
        prevVehicle.z,
        curVehicle.x,
        curVehicle.y,
        curVehicle.z,
        gate
      )
    ) {
      checkpointPassed = session.nextCheckpointIndex;
      session.lastPassedGate = gate;
      session.nextCheckpointIndex++;
    }
  } else {
    // All checkpoints passed -> check finish gate
    if (
      didCrossGate(
        prevVehicle.x,
        prevVehicle.y,
        prevVehicle.z,
        curVehicle.x,
        curVehicle.y,
        curVehicle.z,
        track.finishGate
      )
    ) {
      session.status = 'finished';
      // Push exact final frame
      const finalFrame: GhostFrame = {
        t: tSec,
        x: curVehicle.x,
        y: curVehicle.y,
        z: curVehicle.z,
        yaw: curVehicle.yaw,
        pitch: curVehicle.pitch,
        roll: curVehicle.roll,
        steerAngle: curVehicle.steerAngle,
        frenzyMode: curVehicle.frenzyMode,
      };
      if (encodedKeys !== undefined) {
        finalFrame.keys = encodedKeys;
      }
      session.recordedFrames.push(finalFrame);
      return { checkpointPassed, finished: true };
    }
  }

  return { checkpointPassed, finished: false };
}

/**
 * Recovers vehicle to the last passed checkpoint (or start gate).
 * Resets velocity and Frenzy state cleanly while keeping the race timer running.
 */
export function recoverToCheckpoint(
  session: RaceSessionState,
  track: TrackData
): VehicleState {
  const gate = session.lastPassedGate;
  if (gate.index < 0) {
    return createInitialVehicleState(track);
  }
  return {
    x: gate.x,
    y: gate.y,
    z: gate.z,
    vx: 0,
    vy: 0,
    vz: 0,
    yaw: gate.yaw,
    pitch: 0,
    roll: 0,
    angularVelX: 0,
    angularVelY: 0,
    angularVelZ: 0,
    tippedOver: false,
    steerAngle: 0,
    wheelSpin: 0,
    grounded: true,
    airTime: 0,
    surface: track.samples[gate.sampleIndex]?.surface ?? 'asphalt',
    onTrack: true,
    forwardSpeed: 0,
    backwardSpeed: 0,
    lateralSpeed: 0,
    totalSpeed: 0,
    frenzyMode: false,
    gear: 1,
    gearBoostTimer: 0,
    rpmNorm: 0,
    handbrakeBlend: 0,
    drifting: false,
    rampBoostCooldown: 0,
    nearestSampleIndex: gate.sampleIndex,
    progress: track.samples[gate.sampleIndex]?.t ?? 0,
    wheelCompressions: [0.14, 0.14, 0.14, 0.14],
    wheelCompressionVels: [0, 0, 0, 0],
    wheelVisualOffsets: [0, 0, 0, 0],
    suspensionHeave: 0,
    suspensionHeaveVel: 0,
  };
}

function lerpAngle(a: number, b: number, t: number): number {
  let diff = ((b - a + Math.PI) % (Math.PI * 2)) - Math.PI;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return a + diff * t;
}

export interface GhostReplaySample {
  frame: GhostFrame;
  speed: number;
  forwardSpeed: number;
  backwardSpeed: number;
  lateralSpeed: number;
  drifting: boolean;
  input: ControlInput;
  inputSource: 'recorded' | 'inferred';
}

function inferGhostInputFromKinematics(
  fPrev: GhostFrame | null,
  f0: GhostFrame,
  f1: GhostFrame,
  forwardSpeed: number,
  lateralSpeed: number
): ControlInput {
  const left = f0.steerAngle < -0.08;
  const right = f0.steerAngle > 0.08;

  let throttle = false;
  let reverse = false;

  if (f0.frenzyMode || f1.frenzyMode) {
    reverse = true;
  } else if (forwardSpeed < -0.6) {
    reverse = true;
  } else if (forwardSpeed > 0.4) {
    let forwardAccel = 0;
    if (fPrev && f0.t > fPrev.t) {
      const dtPrev = Math.max(0.01, f0.t - fPrev.t);
      const prevVx = (f0.x - fPrev.x) / dtPrev;
      const prevVz = (f0.z - fPrev.z) / dtPrev;
      const prevFx = -Math.sin(fPrev.yaw);
      const prevFz = -Math.cos(fPrev.yaw);
      const prevFwd = prevVx * prevFx + prevVz * prevFz;
      const dtAvg = Math.max(0.02, 0.5 * (f1.t - fPrev.t));
      forwardAccel = (forwardSpeed - prevFwd) / dtAvg;
    } else {
      forwardAccel = forwardSpeed > 1 ? 5 : 0;
    }

    if (forwardAccel < -18) {
      reverse = true;
    } else if (forwardAccel > -2.5 || forwardSpeed >= 80) {
      throttle = true;
    }
  } else if (f1.t > f0.t) {
    // At very start: check if accelerating forward or reverse in next interval
    const dtNext = Math.max(0.01, f1.t - f0.t);
    const vx = (f1.x - f0.x) / dtNext;
    const vz = (f1.z - f0.z) / dtNext;
    const fx = -Math.sin(f0.yaw);
    const fz = -Math.cos(f0.yaw);
    const nextFwd = vx * fx + vz * fz;
    if (nextFwd > 0.35) throttle = true;
    else if (nextFwd < -0.35) reverse = true;
  }

  const handbrake =
    !f0.frenzyMode &&
    Math.abs(lateralSpeed) > 6.5 &&
    Math.abs(f0.steerAngle) > 0.1;

  return {
    throttle,
    reverse,
    left,
    right,
    handbrake,
  };
}

/**
 * Interpolates ghost pose at race elapsed time tSec.
 */
export function sampleGhostAtTime(
  ghost: GhostRecording | null | undefined,
  tSec: number
): GhostFrame | null {
  return sampleGhostReplay(ghost, tSec)?.frame ?? null;
}

/**
 * Samples full ghost pose, derived speed/drift kinematics, and active input keys
 * (exact recorded key mask if present, or kinematic inference fallback for legacy ghosts).
 */
export function sampleGhostReplay(
  ghost: GhostRecording | null | undefined,
  tSec: number
): GhostReplaySample | null {
  if (!ghost || ghost.frames.length === 0) return null;
  const frames = ghost.frames;
  const n = frames.length;

  let lo = 0;
  let hi = 0;
  let alpha = 0;

  if (tSec <= frames[0].t || n === 1) {
    lo = 0;
    hi = Math.min(1, n - 1);
    alpha = 0;
  } else if (tSec >= frames[n - 1].t) {
    lo = Math.max(0, n - 2);
    hi = n - 1;
    alpha = 1;
  } else {
    lo = 0;
    hi = n - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t <= tSec) lo = mid;
      else hi = mid;
    }
    const span = Math.max(1e-5, frames[hi].t - frames[lo].t);
    alpha = (tSec - frames[lo].t) / span;
  }

  const f0 = frames[lo];
  const f1 = frames[hi];
  const fPrev = lo > 0 ? frames[lo - 1] : null;

  const frame: GhostFrame = {
    t: Math.max(frames[0].t, Math.min(frames[n - 1].t, tSec)),
    x: f0.x + (f1.x - f0.x) * alpha,
    y: f0.y + (f1.y - f0.y) * alpha,
    z: f0.z + (f1.z - f0.z) * alpha,
    yaw: lerpAngle(f0.yaw, f1.yaw, alpha),
    pitch: f0.pitch + (f1.pitch - f0.pitch) * alpha,
    roll: f0.roll + (f1.roll - f0.roll) * alpha,
    steerAngle: f0.steerAngle + (f1.steerAngle - f0.steerAngle) * alpha,
    frenzyMode: alpha < 0.5 ? f0.frenzyMode : f1.frenzyMode,
  };

  const dtSeg = Math.max(1e-4, f1.t - f0.t);
  const vx = n > 1 && f1.t > f0.t ? (f1.x - f0.x) / dtSeg : 0;
  const vz = n > 1 && f1.t > f0.t ? (f1.z - f0.z) / dtSeg : 0;
  const speed = Math.hypot(vx, vz);

  const fx = -Math.sin(frame.yaw);
  const fz = -Math.cos(frame.yaw);
  const rx = Math.cos(frame.yaw);
  const rz = -Math.sin(frame.yaw);
  const forwardSpeed = vx * fx + vz * fz;
  const backwardSpeed = Math.max(0, -forwardSpeed);
  const lateralSpeed = vx * rx + vz * rz;
  const drifting = Math.abs(lateralSpeed) > 6.0 && speed > 10;

  const nearestFrame = alpha < 0.5 ? f0 : f1;
  const recordedMask =
    typeof nearestFrame.keys === 'number' &&
    Number.isInteger(nearestFrame.keys) &&
    nearestFrame.keys >= 0 &&
    nearestFrame.keys <= 31
      ? nearestFrame.keys
      : typeof f0.keys === 'number' &&
          Number.isInteger(f0.keys) &&
          f0.keys >= 0 &&
          f0.keys <= 31
        ? f0.keys
        : null;

  const input =
    recordedMask !== null
      ? decodeControlInput(recordedMask)
      : inferGhostInputFromKinematics(
          fPrev,
          f0,
          f1,
          forwardSpeed,
          lateralSpeed
        );

  if (recordedMask !== null) {
    frame.keys = recordedMask;
  }

  return {
    frame,
    speed,
    forwardSpeed,
    backwardSpeed,
    lateralSpeed,
    drifting,
    input,
    inputSource: recordedMask !== null ? 'recorded' : 'inferred',
  };
}
