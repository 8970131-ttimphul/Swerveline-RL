import type { CheckpointGate, SurfaceType, TrackData, VehicleState } from '../sim/types';
import {
  GEAR_DOWNSHIFT_SPEEDS,
  PHYSICS_CONSTANTS,
  SURFACE_PARAMS,
} from '../sim/physics';
import { sampleTrackAt } from '../sim/trackGen';

export type RLModelId = 'ttimphul-v1.0' | 'ttimphul-v1.1' | 'shadow-v.1.0';

export const OBS_DIM = 30;

export interface SensorSnapshot {
  lookaheadPoints: Array<{ x: number; z: number; headingErr: number }>;
  nextGatePoint: { x: number; z: number; headingErr: number; dist: number };
  lateralNorm: number;
  headingErrNear: number;
  headingErrFar: number;
  curvatureNear: number;
  facingAlign: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function surfaceGripNorm(surface: SurfaceType): number {
  return (SURFACE_PARAMS[surface]?.lateralGrip ?? 8.6) / 8.6;
}

export function getActiveTargetGate(
  track: TrackData,
  checkpointIndex: number
): CheckpointGate {
  if (checkpointIndex >= 0 && checkpointIndex < track.checkpoints.length) {
    return track.checkpoints[checkpointIndex];
  }
  return track.finishGate;
}

/**
 * Extracts a 30-dimensional normalized RL observation vector:
 * Hybrid road lookahead + curvature + checkpoint gates + surface/gear/roll stability.
 */
export function extractObservation(
  vehicle: VehicleState,
  track: TrackData,
  out: Float32Array,
  frenzyModeTarget: boolean = false,
  precomputedLateralOffset?: number,
  nextCheckpointIndex: number = 0,
  skipSnapshot: boolean = false,
  modelId: RLModelId = 'ttimphul-v1.0'
): SensorSnapshot | null {
  const samples = track.samples;
  const maxIdx = samples.length - 1;
  const idx = clamp(vehicle.nearestSampleIndex, 0, maxIdx);
  const curSample = samples[idx];

  const fx = -Math.sin(vehicle.yaw);
  const fz = -Math.cos(vehicle.yaw);
  const rx = Math.cos(vehicle.yaw);
  const rz = -Math.sin(vehicle.yaw);

  const driveSign = frenzyModeTarget ? -1 : 1;
  const dfx = fx * driveSign;
  const dfz = fz * driveSign;
  const drx = rx * driveSign;
  const drz = rz * driveSign;

  // Direct polar vectors to next 2 required checkpoints
  const gate1 = getActiveTargetGate(track, nextCheckpointIndex);
  const g1Dx = gate1.x - vehicle.x;
  const g1Dz = gate1.z - vehicle.z;
  const g1Fwd = g1Dx * dfx + g1Dz * dfz;
  const g1Right = g1Dx * drx + g1Dz * drz;
  const gate1HeadingErr = Math.atan2(g1Right, g1Fwd) / Math.PI;
  const gate1Dist = Math.hypot(g1Dx, g1Dz);
  const gate1DistNorm = clamp(gate1Dist / 140, 0, 2);

  const gate2 = getActiveTargetGate(track, nextCheckpointIndex + 1);
  const g2Dx = gate2.x - vehicle.x;
  const g2Dz = gate2.z - vehicle.z;
  const g2Fwd = g2Dx * dfx + g2Dz * dfz;
  const g2Right = g2Dx * drx + g2Dz * drz;
  const gate2HeadingErr = Math.atan2(g2Right, g2Fwd) / Math.PI;
  const gate2DistNorm = clamp(Math.hypot(g2Dx, g2Dz) / 220, 0, 2);

  let facingAlign = 0;
  let lateralNorm = 0;
  let curvNear = 0;
  let curvFar = 0;
  const offsets = [3, 9, 19, 35];
  const headingErrs: [number, number, number, number] = [0, 0, 0, 0];

  if (false) {
    // Legacy branch removed; all models share the 30-dim hybrid road + checkpoint observation.
    void gate1Dist;
  } else {
    facingAlign = fx * curSample.tx + fz * curSample.tz;

    let lateralOffset = precomputedLateralOffset;
    if (lateralOffset === undefined) {
      const q = sampleTrackAt(track, vehicle.x, vehicle.z, idx);
      lateralOffset = q.lateralOffset;
    }

    const halfW = Math.max(1, curSample.halfWidth);
    lateralNorm = clamp((lateralOffset / halfW) * 0.25, -2.5, 2.5);

    for (let i = 0; i < 4; i++) {
      const sIdx = Math.min(maxIdx, idx + offsets[i]);
      const target = samples[sIdx];
      const dx = target.x - vehicle.x;
      const dz = target.z - vehicle.z;
      const localFwd = dx * dfx + dz * dfz;
      const localRight = dx * drx + dz * drz;
      headingErrs[i] = Math.atan2(localRight, localFwd) / Math.PI;
    }

    const sNearA = samples[Math.min(maxIdx, idx + 3)];
    const sNearB = samples[Math.min(maxIdx, idx + 15)];
    const sFarB = samples[Math.min(maxIdx, idx + 35)];

    curvNear = clamp(
      (sNearA.tx * sNearB.tz - sNearA.tz * sNearB.tx) * 2.2,
      -1,
      1
    );
    curvFar = clamp(
      (sNearB.tx * sFarB.tz - sNearB.tz * sFarB.tx) * 2.2,
      -1,
      1
    );

    out[5] = lateralNorm;
    out[6] = headingErrs[0];
    out[7] = headingErrs[1];
    out[8] = headingErrs[2];
    out[9] = headingErrs[3];
    out[10] = curvNear;
    out[11] = curvFar;
    out[12] = facingAlign;
  }

  // Surface lookahead & biome off-road traction (asphalt=1.0, dirt=0.465, ice=0.134)
  const nearAheadGrip = surfaceGripNorm(samples[Math.min(maxIdx, idx + 8)].surface);
  const farAheadGrip = surfaceGripNorm(samples[Math.min(maxIdx, idx + 22)].surface);
  const offRoadBiomeGrip = surfaceGripNorm(track.biome === 'alpine' ? 'ice' : 'dirt');

  // 7-speed gear ratio & headroom above current gear's downshift floor
  const gearNorm = clamp((vehicle.gear - 1) / (PHYSICS_CONSTANTS.MAX_GEAR - 1), 0, 1);
  const downshiftFloor = GEAR_DOWNSHIFT_SPEEDS[vehicle.gear] ?? 0;
  const downshiftMargin =
    !frenzyModeTarget && vehicle.forwardSpeed >= 0 && vehicle.gear > 1
      ? clamp((vehicle.forwardSpeed - downshiftFloor) / 12, -1, 1)
      : 0;

  out[0] = clamp(vehicle.forwardSpeed / 86, -2, 2);
  out[1] = clamp(vehicle.backwardSpeed / 120, 0, 2);
  out[2] = clamp(vehicle.lateralSpeed / 30, -2, 2);
  out[3] = clamp(vehicle.angularVelY / 3.0, -2, 2);
  out[4] = clamp(vehicle.steerAngle / 0.48, -1, 1);
  out[13] = vehicle.onTrack ? 1 : -1;
  out[14] = vehicle.grounded ? 1 : 0;
  out[15] = surfaceGripNorm(vehicle.surface);
  out[16] = curSample.isRamp ? 1 : 0;
  out[17] = clamp(curSample.ty * 3.0, -1, 1);
  out[18] = gate1HeadingErr;
  out[19] = gate1DistNorm;
  out[20] = gate2HeadingErr;
  out[21] = gate2DistNorm;
  out[22] = nearAheadGrip;
  out[23] = farAheadGrip;
  out[24] = offRoadBiomeGrip;
  out[25] = gearNorm;
  out[26] = downshiftMargin;
  out[27] = clamp(vehicle.roll / PHYSICS_CONSTANTS.ROLL_TIPPED_THRESHOLD, -1.5, 1.5);
  out[28] = clamp(vehicle.angularVelZ / 3.5, -1.5, 1.5);
  out[29] = clamp(vehicle.pitch / PHYSICS_CONSTANTS.PITCH_TIPPED_THRESHOLD, -1.5, 1.5);

  if (skipSnapshot) {
    return null;
  }

  return {
    lookaheadPoints: offsets.map((off, i) => {
      const s = samples[Math.min(maxIdx, idx + off)];
      return { x: s.x, z: s.z, headingErr: headingErrs[i] };
    }),
    nextGatePoint: {
      x: gate1.x,
      z: gate1.z,
      headingErr: gate1HeadingErr,
      dist: gate1Dist,
    },
    lateralNorm,
    headingErrNear: headingErrs[1],
    headingErrFar: headingErrs[3],
    curvatureNear: curvNear,
    facingAlign,
  };
}

