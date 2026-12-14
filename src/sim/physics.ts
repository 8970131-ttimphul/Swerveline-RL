import { resolveCarBarrierCollisions } from './barriers';
import { sampleTrackAt, sampleTrackAtInto } from './trackGen';
import type {
  BarrierObject,
  ControlInput,
  SurfaceQueryResult,
  SurfaceType,
  TrackData,
  VehicleState,
} from './types';

function createEmptyQueryResult(): SurfaceQueryResult {
  return {
    groundY: 0,
    nx: 0,
    ny: 1,
    nz: 0,
    surface: 'asphalt',
    onTrack: true,
    isRamp: false,
    isRampLip: false,
    nearestSampleIndex: 0,
    nearestProgress: 0,
    lateralOffset: 0,
    wallPushX: 0,
    wallPushZ: 0,
    hasGuardrail: false,
  };
}

const _preQuery = createEmptyQueryResult();
const _postQuery = createEmptyQueryResult();
const _wheelQuery = createEmptyQueryResult();
const _barrierProbe = { x: 0, y: 0, z: 0, vx: 0, vz: 0, frenzyMode: false };

export const PHYSICS_CONSTANTS = {
  FIXED_DT: 1 / 60,
  GRAVITY: 38.5,
  NORMAL_FORWARD_ACCEL: 15.5 / 1.5,
  NORMAL_MAX_FORWARD_SPEED: 86.0,
  NORMAL_BACKWARD_ACCEL: 12.5 / 1.5,
  NORMAL_BACKWARD_SPEED_LIMIT: 38.0,
  FRENZY_SPEED_THRESHOLD: 30.0,
  FRENZY_ACCEL_MULTIPLIER: 2.0,
  BRAKE_DECEL: 52.0,
  COAST_DECEL: 10.5,
  BASE_TURN_RATE: 2.55,
  RAMP_SPEED_BOOST: 1.22,
  MAX_GEAR: 7,
  GEAR_BOOST_DURATION: 0.36,
  GEAR_BOOST_IMPULSE: 1.4 / 1.5,
  GEAR_BOOST_ACCEL_BONUS: 10.0 / 1.5,
  AIR_PITCH_TORQUE: 5.4,
  AIR_PITCH_DAMPING: 1.8,
  AIR_ROLL_TORQUE: 9.8,
  AIR_ROLL_DAMPING: 2.0,
  TIP_RECOVERY_ROLL_TORQUE: 12.5,
  ROLL_TIP_ANGLE: 0.74, // ~42.4 deg center-of-mass balance angle (lower CG resists tipping)
  ROLL_TIPPED_THRESHOLD: 1.15, // ~66 deg -> vehicle is on its side/roof
  PITCH_TIP_ANGLE: 0.75,
  PITCH_TIPPED_THRESHOLD: 1.15,
  SUSPENSION_STIFFNESS: 17.0,
  ROLL_DAMPING: 3.0,
  PITCH_STIFFNESS: 20.0,
  PITCH_DAMPING: 2.7,
  CG_ROLL_GAIN: 0.098,
  CG_PITCH_GAIN: 0.072,
  GRAVITY_TIP_TORQUE: 11.5,
  OFF_WHEEL_BOUNCE_RESTITUTION: 0.34,
  OFF_WHEEL_BOUNCE_MIN_IMPACT: 6.0,
  OFF_WHEEL_BOUNCE_MAX_VY: 8.5,
  WHEEL_REST_COMPRESSION: 0.14,
  WHEEL_MAX_TRAVEL: 0.30,
  WHEEL_SPRING_STIFFNESS: 68.75,
  WHEEL_DAMPER: 6.0,
  WHEEL_BUMP_STOP_STIFFNESS: 140.0,
  SUSPENSION_ROLL_INERTIA: 15.0,
  SUSPENSION_PITCH_INERTIA: 19.5,
} as const;

// Wheel mount offsets in car-local (X right, Z rear) matching CarBuilder.ts [FL, FR, RL, RR]
export const WHEEL_MOUNTS = [
  { id: 'fl', lx: -0.98, lz: -1.24 },
  { id: 'fr', lx: 0.98, lz: -1.24 },
  { id: 'rl', lx: -1.0, lz: 1.24 },
  { id: 'rr', lx: 1.0, lz: 1.24 },
] as const;

// Speed thresholds (u/s) for automatic 7-speed transmission with hysteresis
export const GEAR_UPSHIFT_SPEEDS = [0, 14, 26, 39, 52, 64, 75] as const;
export const GEAR_DOWNSHIFT_SPEEDS = [0, 0, 10, 21, 33, 45, 57, 68] as const;
const GEAR_TORQUE_MULTS = [0, 0.86, 0.92, 0.98, 1.0, 0.94, 0.86, 0.78] as const;

interface SurfacePhysicsParams {
  lateralGrip: number;
  rollingDrag: number;
  accelMult: number;
  turnMult: number;
}

export const SURFACE_PARAMS: Record<SurfaceType, SurfacePhysicsParams> = {
  asphalt: {
    lateralGrip: 8.6,
    rollingDrag: 0.22,
    accelMult: 1.0,
    turnMult: 1.0,
  },
  dirt: {
    lateralGrip: 4.0,
    rollingDrag: 0.36,
    accelMult: 0.9,
    turnMult: 0.9,
  },
  ice: {
    lateralGrip: 1.15,
    rollingDrag: 0.08,
    accelMult: 0.72,
    turnMult: 0.62,
  },
};

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function normalizeAngle(a: number): number {
  let r = (a + Math.PI) % (Math.PI * 2);
  if (r < 0) r += Math.PI * 2;
  return r - Math.PI;
}

export function createInitialVehicleState(track: TrackData): VehicleState {
  const gate = track.startGate;
  const spawnX = gate.x - gate.tx * 4;
  const spawnZ = gate.z - gate.tz * 4;
  const q = sampleTrackAt(track, spawnX, spawnZ, gate.sampleIndex);
  return {
    x: spawnX,
    y: q.groundY,
    z: spawnZ,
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
    surface: q.surface,
    onTrack: q.onTrack,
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
    nearestSampleIndex: q.nearestSampleIndex,
    progress: q.nearestProgress,
    wheelCompressions: [
      PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
      PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
      PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
      PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
    ],
    wheelCompressionVels: [0, 0, 0, 0],
    wheelVisualOffsets: [0, 0, 0, 0],
    suspensionHeave: 0,
    suspensionHeaveVel: 0,
  };
}

/**
 * Pure Frenzy Mode evaluator matching the exact specification:
 * frenzyMode = isMovingBackward && backwardSpeed > 30 && reverseKeyHeld
 */
export function evaluateFrenzyMode(
  backwardSpeed: number,
  reverseHeld: boolean
): {
  frenzyMode: boolean;
  backwardAcceleration: number;
  backwardSpeedLimit: number;
} {
  const isMovingBackward = backwardSpeed > 0;
  const frenzyMode =
    isMovingBackward &&
    backwardSpeed > PHYSICS_CONSTANTS.FRENZY_SPEED_THRESHOLD &&
    reverseHeld;

  if (frenzyMode) {
    return {
      frenzyMode: true,
      backwardAcceleration:
        PHYSICS_CONSTANTS.FRENZY_ACCEL_MULTIPLIER *
        PHYSICS_CONSTANTS.NORMAL_FORWARD_ACCEL,
      backwardSpeedLimit: Infinity,
    };
  }

  return {
    frenzyMode: false,
    backwardAcceleration: PHYSICS_CONSTANTS.NORMAL_BACKWARD_ACCEL,
    backwardSpeedLimit: PHYSICS_CONSTANTS.NORMAL_BACKWARD_SPEED_LIMIT,
  };
}

/**
 * Advances vehicle physics by a single fixed timestep dt.
 * Optionally accepts a custom surface sampler for isolated unit tests.
 */
export function stepVehiclePhysics(
  state: VehicleState,
  input: ControlInput,
  track: TrackData,
  dt: number = PHYSICS_CONSTANTS.FIXED_DT,
  customSampler?: (x: number, z: number, hintIdx: number) => SurfaceQueryResult,
  barriers?: BarrierObject[],
  outState?: VehicleState
): VehicleState {
  const activeBarriers = barriers ?? (customSampler ? [] : track.barriers);

  let {
    x,
    y,
    z,
    vx,
    vy,
    vz,
    yaw,
    pitch,
    roll,
    angularVelX,
    angularVelY,
    angularVelZ,
    tippedOver,
    steerAngle,
    wheelSpin,
    grounded,
    airTime,
    handbrakeBlend,
    gear,
    gearBoostTimer,
    rampBoostCooldown,
    nearestSampleIndex,
  } = state;

  let wheelCompressions: [number, number, number, number];
  let wheelCompressionVels: [number, number, number, number];
  let wheelVisualOffsets: [number, number, number, number];

  if (outState) {
    wheelCompressions = outState.wheelCompressions;
    wheelCompressionVels = outState.wheelCompressionVels;
    wheelVisualOffsets = outState.wheelVisualOffsets;
    if (state.wheelCompressions) {
      for (let i = 0; i < 4; i++) {
        wheelCompressions[i] = state.wheelCompressions[i];
        wheelCompressionVels[i] = state.wheelCompressionVels[i];
        wheelVisualOffsets[i] = state.wheelVisualOffsets[i];
      }
    } else {
      for (let i = 0; i < 4; i++) {
        wheelCompressions[i] = PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION;
        wheelCompressionVels[i] = 0;
        wheelVisualOffsets[i] = 0;
      }
    }
  } else {
    wheelCompressions = state.wheelCompressions
      ? [...state.wheelCompressions]
      : [
          PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
          PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
          PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
          PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
        ];
    wheelCompressionVels = state.wheelCompressionVels
      ? [...state.wheelCompressionVels]
      : [0, 0, 0, 0];
    wheelVisualOffsets = state.wheelVisualOffsets
      ? [...state.wheelVisualOffsets]
      : [0, 0, 0, 0];
  }

  let suspensionHeave = state.suspensionHeave ?? 0;
  let suspensionHeaveVel = state.suspensionHeaveVel ?? 0;

  if (rampBoostCooldown > 0) {
    rampBoostCooldown = Math.max(0, rampBoostCooldown - dt);
  }
  if (gearBoostTimer > 0) {
    gearBoostTimer = Math.max(0, gearBoostTimer - dt);
  }

  // Forward (yaw=0 -> -Z) and Right (yaw=0 -> +X) basis vectors
  const fx = -Math.sin(yaw);
  const fz = -Math.cos(yaw);
  const rx = Math.cos(yaw);
  const rz = -Math.sin(yaw);

  // Query current surface under vehicle
  const query = customSampler
    ? customSampler(x, z, nearestSampleIndex)
    : sampleTrackAtInto(track, x, z, nearestSampleIndex, _preQuery);
  nearestSampleIndex = query.nearestSampleIndex;
  const surface = query.surface;
  const surf = SURFACE_PARAMS[surface];

  // Decompose current horizontal velocity into vehicle local space
  let vForward = vx * fx + vz * fz;
  let vLateral = vx * rx + vz * rz;
  const forwardSpeedBefore = vForward;
  const backwardSpeedBefore = Math.max(0, -vForward);

  // Smooth handbrake engagement and gradual traction restoration on release
  if (input.handbrake) {
    handbrakeBlend = clamp(handbrakeBlend + dt * 12.0, 0, 1);
  } else {
    handbrakeBlend = clamp(handbrakeBlend - dt * 3.0, 0, 1);
  }

  // Evaluate Fast Backward / Frenzy Mode on every physics tick
  const frenzyEval = evaluateFrenzyMode(backwardSpeedBefore, input.reverse);
  const frenzyMode = frenzyEval.frenzyMode;

  // Steering input (-1 left, +1 right)
  const rawSteer = (input.right ? 1 : 0) - (input.left ? 1 : 0);
  steerAngle = lerp(steerAngle, rawSteer * 0.48, clamp(dt * 14, 0, 1));

  // Automatic 7-speed transmission shifting & upshift climb boost
  gear = clamp(Math.round(gear || 1), 1, PHYSICS_CONSTANTS.MAX_GEAR);
  if (vForward < -0.5 || frenzyMode) {
    gear = 1;
    gearBoostTimer = 0;
  } else if (grounded && !tippedOver) {
    if (
      gear < PHYSICS_CONSTANTS.MAX_GEAR &&
      vForward >= GEAR_UPSHIFT_SPEEDS[gear]
    ) {
      gear += 1;
      if (input.throttle && !input.reverse) {
        gearBoostTimer = PHYSICS_CONSTANTS.GEAR_BOOST_DURATION;
        vForward = Math.min(
          PHYSICS_CONSTANTS.NORMAL_MAX_FORWARD_SPEED + 2.5,
          vForward + PHYSICS_CONSTANTS.GEAR_BOOST_IMPULSE * surf.accelMult
        );
      }
    } else {
      while (gear > 1 && vForward < GEAR_DOWNSHIFT_SPEEDS[gear]) {
        gear -= 1;
      }
    }
  }

  // Longitudinal acceleration & braking
  if (grounded && !tippedOver) {
    if (input.throttle && !input.reverse) {
      if (vForward < -0.6) {
        // Braking from reverse
        vForward += PHYSICS_CONSTANTS.BRAKE_DECEL * surf.accelMult * dt;
        if (vForward > 0) vForward *= 0.5;
      } else {
        // Normal forward acceleration shaped by active 7-speed gear & climb boost
        const gearTorque = GEAR_TORQUE_MULTS[gear] ?? 0.8;
        const boostExtra =
          gearBoostTimer > 0 ? PHYSICS_CONSTANTS.GEAR_BOOST_ACCEL_BONUS : 0;
        const effectiveMax =
          PHYSICS_CONSTANTS.NORMAL_MAX_FORWARD_SPEED +
          (gearBoostTimer > 0 ? 2.5 : 0);

        if (vForward < effectiveMax) {
          const speedRatio = clamp(
            vForward / PHYSICS_CONSTANTS.NORMAL_MAX_FORWARD_SPEED,
            0,
            1
          );
          const accelScale = Math.max(0.18, 1.0 - 0.35 * Math.pow(speedRatio, 1.25));
          const accel =
            (PHYSICS_CONSTANTS.NORMAL_FORWARD_ACCEL * gearTorque * accelScale +
              boostExtra) *
            surf.accelMult;
          vForward = Math.min(effectiveMax, vForward + accel * dt);
        } else {
          vForward = lerp(
            vForward,
            PHYSICS_CONSTANTS.NORMAL_MAX_FORWARD_SPEED,
            clamp(dt * 1.4, 0, 1)
          );
        }
      }
    } else if (input.reverse) {
      if (vForward > 0.6) {
        // Braking from forward motion
        vForward -= PHYSICS_CONSTANTS.BRAKE_DECEL * surf.accelMult * dt;
        if (vForward < 0) vForward *= 0.5;
      } else if (frenzyMode) {
        // Frenzy Mode: 2x normal forward acceleration, NO backward speed cap!
        vForward -= frenzyEval.backwardAcceleration * dt;
      } else {
        // Normal reverse capped at normal backward limit (38)
        const curBack = -vForward;
        if (curBack < frenzyEval.backwardSpeedLimit) {
          const nextBack = Math.min(
            frenzyEval.backwardSpeedLimit,
            curBack + frenzyEval.backwardAcceleration * surf.accelMult * dt
          );
          vForward = -nextBack;
        }
      }
    } else {
      // Coasting deceleration (gentle rolling drag)
      const decel =
        (PHYSICS_CONSTANTS.COAST_DECEL * 0.45 +
          Math.abs(vForward) * surf.rollingDrag) *
        dt;
      if (Math.abs(vForward) <= decel) {
        vForward = 0;
      } else {
        vForward -= Math.sign(vForward) * decel;
      }
    }

    if (handbrakeBlend > 0.01 && !frenzyMode) {
      vForward *= Math.exp(-0.65 * handbrakeBlend * dt);
    }
  } else if (grounded && tippedOver) {
    // Sliding/scraping on roof or side slows down smoothly
    const scrapeDrag = Math.exp(-1.8 * dt);
    vForward *= scrapeDrag;
    vLateral *= scrapeDrag;
  }

  // Steering & rotational yaw momentum
  const horizSpeed = Math.hypot(vForward, vLateral);
  if (grounded && horizSpeed > 0.35 && !tippedOver) {
    const lowSpeedRamp = clamp(horizSpeed / 10.0, 0, 1);
    const highSpeedTaper = Math.max(0.24, 1.0 / (1.0 + horizSpeed * 0.0085));
    const steerDir = vForward >= -0.4 ? 1 : -1;
    const handbrakeTurnBoost = 1.0 + 0.38 * handbrakeBlend;

    const targetYawRate =
      -rawSteer *
      PHYSICS_CONSTANTS.BASE_TURN_RATE *
      lowSpeedRamp *
      highSpeedTaper *
      surf.turnMult *
      handbrakeTurnBoost *
      steerDir;

    const yawResponse = (1.0 + 3.5 * surf.turnMult) * 2.4;
    angularVelY = lerp(angularVelY, targetYawRate, clamp(dt * yawResponse, 0, 1));
  } else {
    angularVelY = lerp(
      angularVelY,
      0,
      clamp(dt * (tippedOver ? 4 : grounded ? 10 : 2.2), 0, 1)
    );
  }

  yaw += angularVelY * dt;

  // Recompute basis after yaw update, then apply lateral grip & compute lateral G-force
  const nfx = -Math.sin(yaw);
  const nfz = -Math.cos(yaw);
  const nrx = Math.cos(yaw);
  const nrz = -Math.sin(yaw);

  let lateralForceAccel = 0;

  if (grounded) {
    const preWorldVx = vForward * fx + vLateral * rx;
    const preWorldVz = vForward * fz + vLateral * rz;

    vForward = preWorldVx * nfx + preWorldVz * nfz;
    const preNewLateral = preWorldVx * nrx + preWorldVz * nrz;

    if (!tippedOver) {
      const effectiveLateralGrip =
        surf.lateralGrip * (1.0 - 0.72 * handbrakeBlend);
      vLateral = preNewLateral * Math.exp(-effectiveLateralGrip * dt);

      // Lateral force comes from both tire grip bite and centripetal cornering load
      const gripBiteAccel = (preNewLateral - vLateral) / Math.max(dt, 1e-4);
      const centripetalAccel = vForward * angularVelY;
      lateralForceAccel = gripBiteAccel * 0.5 + centripetalAccel * 0.65;

      // Slight drift scrubbing when sliding sideways without Frenzy Mode
      if (!frenzyMode && Math.abs(vLateral) > 5) {
        vForward *= Math.exp(-0.18 * (1 - handbrakeBlend * 0.3) * dt);
      }
    } else {
      vLateral = preNewLateral * Math.exp(-1.8 * dt);
    }

    vx = vForward * nfx + vLateral * nrx;
    vz = vForward * nfz + vLateral * nrz;
  } else {
    // Airborne: preserve horizontal momentum almost entirely (minimal air drag)
    const airDrag = frenzyMode ? 1.0 : Math.exp(-0.04 * dt);
    vx *= airDrag;
    vz *= airDrag;
  }

  // Sub-step horizontal movement to prevent tunneling through barrier objects at Frenzy speeds
  const stepDist = Math.hypot(vx, vz) * dt;
  const subSteps = clamp(Math.ceil(stepDist / 1.8), 1, 20);
  const subDt = dt / subSteps;

  let postQuery = query;
  let landingImpactVy = 0;

  // Car world-up vector in 'YXZ' Euler order (evaluated once for landing check)
  const upX =
    -Math.sin(roll) * Math.cos(yaw) +
    Math.cos(roll) * Math.sin(pitch) * Math.sin(yaw);
  const upY = Math.cos(roll) * Math.cos(pitch);
  const upZ =
    Math.sin(roll) * Math.sin(yaw) +
    Math.cos(roll) * Math.sin(pitch) * Math.cos(yaw);

  for (let s = 0; s < subSteps; s++) {
    x += vx * subDt;
    z += vz * subDt;

    if (!grounded) {
      vy -= PHYSICS_CONSTANTS.GRAVITY * subDt;
      y += vy * subDt;
    }

    // Independent BarrierObject OBB collision response (deflects without knocking/moving barrier)
    if (activeBarriers.length > 0) {
      _barrierProbe.x = x;
      _barrierProbe.y = y;
      _barrierProbe.z = z;
      _barrierProbe.vx = vx;
      _barrierProbe.vz = vz;
      _barrierProbe.frenzyMode = frenzyMode;
      const col = resolveCarBarrierCollisions(_barrierProbe, activeBarriers);
      if (col.hitCount > 0) {
        x = col.x;
        z = col.z;
        vx = col.vx;
        vz = col.vz;
      }
    }

    postQuery = customSampler
      ? customSampler(x, z, nearestSampleIndex)
      : sampleTrackAtInto(track, x, z, nearestSampleIndex, _postQuery);
    nearestSampleIndex = postQuery.nearestSampleIndex;

    if (!grounded) {
      if (y <= postQuery.groundY) {
        // Compute alignment of car's roof-up axis with ground normal on touchdown
        const landingDot =
          upX * postQuery.nx + upY * postQuery.ny + upZ * postQuery.nz;
        const landedOnWheels = landingDot >= 0.5;
        const impactSpeed = -vy;

        if (
          !landedOnWheels &&
          impactSpeed > PHYSICS_CONSTANTS.OFF_WHEEL_BOUNCE_MIN_IMPACT
        ) {
          // Gentle, non-aggressive chassis bounce off the ground when landing not on wheels
          y = postQuery.groundY + 0.02;
          vy = Math.min(
            PHYSICS_CONSTANTS.OFF_WHEEL_BOUNCE_MAX_VY,
            impactSpeed * PHYSICS_CONSTANTS.OFF_WHEEL_BOUNCE_RESTITUTION
          );
          grounded = false;
          airTime = 0;

          const hLen = Math.hypot(vx, vz);
          const bounceSpeedAdd = Math.min(5.5, 2.0 + impactSpeed * 0.14);
          if (hLen > 0.5) {
            vx += (vx / hLen) * bounceSpeedAdd;
            vz += (vz / hLen) * bounceSpeedAdd;
          } else {
            vx += nfx * bounceSpeedAdd;
            vz += nfz * bounceSpeedAdd;
          }
          angularVelX *= 0.8;
          angularVelZ *= 0.8;
          tippedOver = true;
        } else {
          // Landed on wheels (or settled softly): stick cleanly with horizontal momentum preserved
          y = postQuery.groundY;
          landingImpactVy = Math.max(landingImpactVy, impactSpeed);
          vy = 0;
          grounded = true;
          airTime = 0;
          if (!landedOnWheels) {
            tippedOver = true;
          }
        }
      } else {
        airTime += subDt;
      }
    } else {
      if (
        !tippedOver &&
        postQuery.isRampLip &&
        rampBoostCooldown <= 0 &&
        vForward > 16
      ) {
        vx *= PHYSICS_CONSTANTS.RAMP_SPEED_BOOST;
        vz *= PHYSICS_CONSTANTS.RAMP_SPEED_BOOST;
        const boostedSpeed = Math.hypot(vx, vz);
        vy = Math.max(vy, boostedSpeed * 0.25 + 3.8);
        grounded = false;
        airTime = 0;
        rampBoostCooldown = 0.45;
      } else if (postQuery.groundY < y - 0.55) {
        grounded = false;
        airTime += subDt;
      } else {
        y = postQuery.groundY;
        vy = 0;
      }
    }
  }

  // Recompute updated forward/backward/lateral speeds and longitudinal accel
  const finalForwardSpeed = vx * nfx + vz * nfz;
  const finalBackwardSpeed = Math.max(0, -finalForwardSpeed);
  const finalLateralSpeed = vx * nrx + vz * nrz;
  const totalSpeed = Math.hypot(vx, vy, vz);
  const finalFrenzy = evaluateFrenzyMode(finalBackwardSpeed, input.reverse);
  const longitudinalAccel = clamp(
    (finalForwardSpeed - forwardSpeedBefore) / Math.max(dt, 1e-4),
    -65,
    65
  );

  // 4-Wheel Independent Suspension Spring-Damper & Pitch/Roll Dynamics
  if (!grounded) {
    // Air control:
    // W = tip forward (nose down, pitch < 0), S = tip backward (nose up, pitch > 0)
    const pitchInput = (input.reverse ? 1 : 0) - (input.throttle ? 1 : 0);
    angularVelX += pitchInput * PHYSICS_CONSTANTS.AIR_PITCH_TORQUE * dt;
    angularVelX *= Math.exp(-PHYSICS_CONSTANTS.AIR_PITCH_DAMPING * dt);
    pitch = normalizeAngle(pitch + angularVelX * dt);

    // Left = roll to the left (roll > 0), Right = roll to the right (roll < 0)
    const airRollInput = (input.left ? 1 : 0) - (input.right ? 1 : 0);
    angularVelZ += airRollInput * PHYSICS_CONSTANTS.AIR_ROLL_TORQUE * dt;
    angularVelZ *= Math.exp(-PHYSICS_CONSTANTS.AIR_ROLL_DAMPING * dt);
    roll = normalizeAngle(roll + angularVelZ * dt);

    // Unloaded springs extend the 4 wheels smoothly down to full droop while chassis heave settles
    const heaveAccelAir = -32.0 * suspensionHeave - 10.0 * suspensionHeaveVel;
    suspensionHeaveVel += heaveAccelAir * dt;
    suspensionHeave = clamp(suspensionHeave + suspensionHeaveVel * dt, -0.14, 0.18);

    for (let i = 0; i < 4; i++) {
      const springAccel = -110.0 * wheelCompressions[i] - 15.0 * wheelCompressionVels[i];
      wheelCompressionVels[i] += springAccel * dt;
      wheelCompressions[i] = clamp(
        wheelCompressions[i] + wheelCompressionVels[i] * dt,
        0,
        PHYSICS_CONSTANTS.WHEEL_MAX_TRAVEL
      );
      wheelVisualOffsets[i] = clamp(
        wheelCompressions[i] - PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
        -0.14,
        0.16
      );
    }
  } else if (tippedOver) {
    // Tipped over on ground: free angular momentum with player A/D roll-over & W/S pitch recovery
    const recoverRollInput = (input.left ? 1 : 0) - (input.right ? 1 : 0);
    const recoverPitchInput = (input.reverse ? 1 : 0) - (input.throttle ? 1 : 0);
    const forwardSlope = -(postQuery.nx * nfx + postQuery.nz * nfz);
    const slopePitch = clamp(
      Math.asin(clamp(forwardSlope, -0.95, 0.95)),
      -0.65,
      0.65
    );

    angularVelZ +=
      recoverRollInput * PHYSICS_CONSTANTS.TIP_RECOVERY_ROLL_TORQUE * dt;
    const rollFriction =
      recoverRollInput !== 0 ? 2.4 : horizSpeed > 12 ? 1.15 : 2.6;
    angularVelZ *= Math.exp(-rollFriction * dt);
    roll = normalizeAngle(roll + angularVelZ * dt);

    angularVelX += recoverPitchInput * 6.0 * dt;
    const pitchFriction =
      recoverPitchInput !== 0 ? 2.4 : horizSpeed > 12 ? 1.4 : 3.0;
    angularVelX *= Math.exp(-pitchFriction * dt);
    pitch = normalizeAngle(pitch + angularVelX * dt);

    suspensionHeave = lerp(suspensionHeave, 0, clamp(dt * 8, 0, 1));
    suspensionHeaveVel *= Math.exp(-8 * dt);
    for (let i = 0; i < 4; i++) {
      wheelCompressions[i] = lerp(wheelCompressions[i], 0.04, clamp(dt * 10, 0, 1));
      wheelCompressionVels[i] = 0;
      wheelVisualOffsets[i] = clamp(
        wheelCompressions[i] - PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
        -0.14,
        0.16
      );
    }

    // Recompute car up-vector dot ground normal to detect when wheels touch back down
    const curUpX =
      -Math.sin(roll) * Math.cos(yaw) +
      Math.cos(roll) * Math.sin(pitch) * Math.sin(yaw);
    const curUpY = Math.cos(roll) * Math.cos(pitch);
    const curUpZ =
      Math.sin(roll) * Math.sin(yaw) +
      Math.cos(roll) * Math.sin(pitch) * Math.cos(yaw);
    const upDotGround =
      curUpX * postQuery.nx + curUpY * postQuery.ny + curUpZ * postQuery.nz;

    if (upDotGround > 0.58) {
      if (Math.cos(pitch) < 0 && Math.cos(roll) < 0) {
        yaw = normalizeAngle(yaw + Math.PI);
        pitch = slopePitch;
        roll = normalizeAngle(roll - Math.PI);
      }
      tippedOver = false;
    }
  } else {
    // Grounded upright: 4 independent wheel springs + dampers drive heave, pitch, and roll
    const forwardSlope = -(postQuery.nx * nfx + postQuery.nz * nfz);
    const targetPitch = clamp(
      Math.asin(clamp(forwardSlope, -0.95, 0.95)),
      -0.65,
      0.65
    );
    const sideSlope = postQuery.nx * nrx + postQuery.nz * nrz;
    const terrainBankRoll = clamp(
      Math.asin(clamp(-sideSlope, -0.7, 0.7)),
      -0.35,
      0.35
    );

    // Touchdown energy compresses the chassis down onto its 4 wheel springs
    if (landingImpactVy > 1.5) {
      suspensionHeaveVel -= clamp(landingImpactVy * 0.42, 0, 7.5);
      angularVelX -= clamp(landingImpactVy * 0.08, 0, 1.8);
      angularVelZ +=
        Math.sin(x * 1.1 + z * 0.9) * clamp(landingImpactVy * 0.05, 0, 1.2);
    }

    // Sample terrain height directly under each of the 4 wheels + subtle road surface ripples
    const wheelGroundDeltas: [number, number, number, number] = [0, 0, 0, 0];
    const roughAmp = surface === 'dirt' ? 0.028 : surface === 'ice' ? 0.010 : 0.008;
    const speedFactor = horizSpeed > 1.5 ? clamp((horizSpeed - 1.5) / 35, 0, 1.3) : 0;

    for (let i = 0; i < 4; i++) {
      const m = WHEEL_MOUNTS[i];
      const wx = x + m.lx * nrx - m.lz * nfx;
      const wz = z + m.lx * nrz - m.lz * nfz;
      const wQuery = customSampler
        ? customSampler(wx, wz, nearestSampleIndex)
        : sampleTrackAtInto(track, wx, wz, nearestSampleIndex, _wheelQuery);
      const microBump =
        speedFactor > 0
          ? Math.sin(wx * 0.55 + wz * 0.41 + i * 1.7) *
            Math.cos(wz * 0.37 - wx * 0.29) *
            roughAmp *
            speedFactor
          : 0;
      wheelGroundDeltas[i] = wQuery.groundY + microBump - y;
    }

    const pitchTransferTorque =
      longitudinalAccel * PHYSICS_CONSTANTS.CG_PITCH_GAIN;
    const overturnTorque =
      -lateralForceAccel *
      PHYSICS_CONSTANTS.CG_ROLL_GAIN *
      (1.0 - 0.32 * handbrakeBlend);

    // 2 sub-steps for crisp, numerically stable 4-wheel spring-damper integration
    const springSubSteps = 2;
    const h = dt / springSubSteps;

    for (let ss = 0; ss < springSubSteps; ss++) {
      const sinP = Math.sin(pitch);
      const cosP = Math.cos(pitch);
      const sinR = Math.sin(roll);
      const cosR = Math.cos(roll);

      let totalNormal = 0;
      let springPitchTorque = 0;
      let springRollTorque = 0;

      for (let i = 0; i < 4; i++) {
        const m = WHEEL_MOUNTS[i];
        const chassisMountY =
          suspensionHeave + m.lx * sinR * cosP - m.lz * sinP;
        const rawComp =
          PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION +
          wheelGroundDeltas[i] -
          chassisMountY;
        const comp = rawComp > 0 ? rawComp : 0;

        // Mount vertical velocity relative to ground (+up -> negative compression rate)
        const mountVelY =
          suspensionHeaveVel +
          m.lx * cosR * cosP * angularVelZ -
          m.lz * cosP * angularVelX;
        const compVel = comp > 0 ? -mountVelY : 0;

        wheelCompressions[i] = clamp(comp, 0, PHYSICS_CONSTANTS.WHEEL_MAX_TRAVEL * 1.6);
        wheelCompressionVels[i] = compVel;

        let normalForce = 0;
        if (comp > 0) {
          const linear = PHYSICS_CONSTANTS.WHEEL_SPRING_STIFFNESS * comp;
          const excess = Math.max(
            0,
            comp - PHYSICS_CONSTANTS.WHEEL_MAX_TRAVEL * 0.85
          );
          const bumpStop =
            PHYSICS_CONSTANTS.WHEEL_BUMP_STOP_STIFFNESS * Math.min(0.18, excess);
          const damper = PHYSICS_CONSTANTS.WHEEL_DAMPER * compVel;
          normalForce = Math.max(0, linear + bumpStop + damper);
        }

        totalNormal += normalForce;
        springPitchTorque += normalForce * -m.lz;
        springRollTorque += normalForce * m.lx;
      }

      // Vertical body heave driven by sum of the 4 wheel springs vs gravity
      const netHeaveAccel =
        totalNormal - PHYSICS_CONSTANTS.GRAVITY - 1.5 * suspensionHeaveVel;
      suspensionHeaveVel += netHeaveAccel * h;
      suspensionHeave += suspensionHeaveVel * h;
      if (suspensionHeave < -0.14) {
        suspensionHeave = -0.14;
        if (suspensionHeaveVel < 0) suspensionHeaveVel *= 0.25;
      } else if (suspensionHeave > 0.18) {
        suspensionHeave = 0.18;
        if (suspensionHeaveVel > 0) suspensionHeaveVel *= 0.25;
      }

      const relPitch = normalizeAngle(pitch - targetPitch);
      const relRoll = normalizeAngle(roll - terrainBankRoll);

      // Pitch dynamics: 4-wheel springs vs weight transfer & tip-over past balance angle
      const pitchRestoring =
        Math.abs(relPitch) < PHYSICS_CONSTANTS.PITCH_TIP_ANGLE
          ? springPitchTorque / PHYSICS_CONSTANTS.SUSPENSION_PITCH_INERTIA
          : Math.sign(relPitch) *
            PHYSICS_CONSTANTS.GRAVITY_TIP_TORQUE *
            Math.sin(Math.min(Math.PI * 0.5, Math.abs(relPitch)));
      const pitchAccel =
        pitchTransferTorque + pitchRestoring - 1.3 * angularVelX;
      angularVelX += pitchAccel * h;
      pitch = normalizeAngle(pitch + angularVelX * h);

      // Roll dynamics: 4-wheel springs vs lateral G-force overturn & tip-over past balance angle
      const cgShiftFactor = clamp(
        1.0 - 0.22 * (Math.abs(relRoll) / PHYSICS_CONSTANTS.ROLL_TIP_ANGLE),
        0.62,
        1.0
      );
      const rollRestoring =
        Math.abs(relRoll) < PHYSICS_CONSTANTS.ROLL_TIP_ANGLE
          ? (springRollTorque / PHYSICS_CONSTANTS.SUSPENSION_ROLL_INERTIA) *
            cgShiftFactor
          : Math.sign(relRoll) *
            PHYSICS_CONSTANTS.GRAVITY_TIP_TORQUE *
            Math.sin(Math.min(Math.PI * 0.5, Math.abs(relRoll)));
      const rollAccel = overturnTorque + rollRestoring - 1.65 * angularVelZ;
      angularVelZ += rollAccel * h;
      roll = normalizeAngle(roll + angularVelZ * h);
    }

    for (let i = 0; i < 4; i++) {
      wheelVisualOffsets[i] = clamp(
        wheelCompressions[i] - PHYSICS_CONSTANTS.WHEEL_REST_COMPRESSION,
        -0.14,
        0.16
      );
    }

    const relPitchAfter = normalizeAngle(pitch - targetPitch);
    const relRollAfter = normalizeAngle(roll - terrainBankRoll);
    const curUpX =
      -Math.sin(roll) * Math.cos(yaw) +
      Math.cos(roll) * Math.sin(pitch) * Math.sin(yaw);
    const curUpY = Math.cos(roll) * Math.cos(pitch);
    const curUpZ =
      Math.sin(roll) * Math.sin(yaw) +
      Math.cos(roll) * Math.sin(pitch) * Math.cos(yaw);
    const upDotGround =
      curUpX * postQuery.nx + curUpY * postQuery.ny + curUpZ * postQuery.nz;

    if (
      Math.abs(relRollAfter) >= PHYSICS_CONSTANTS.ROLL_TIPPED_THRESHOLD ||
      Math.abs(relPitchAfter) >= PHYSICS_CONSTANTS.PITCH_TIPPED_THRESHOLD ||
      upDotGround < 0.42
    ) {
      tippedOver = true;
    }
  }

  wheelSpin += finalForwardSpeed * dt * 1.6;
  const drifting =
    grounded &&
    !tippedOver &&
    (Math.abs(finalLateralSpeed) > 6.5 || (handbrakeBlend > 0.25 && horizSpeed > 10));

  const gearLow = gear === 1 ? 0 : GEAR_DOWNSHIFT_SPEEDS[gear];
  const gearHigh =
    gear < PHYSICS_CONSTANTS.MAX_GEAR
      ? GEAR_UPSHIFT_SPEEDS[gear]
      : PHYSICS_CONSTANTS.NORMAL_MAX_FORWARD_SPEED;
  const rpmNorm =
    finalForwardSpeed >= 0
      ? clamp(
          (finalForwardSpeed - gearLow) / Math.max(1, gearHigh - gearLow),
          0.12,
          1
        )
      : clamp(
          -finalForwardSpeed / PHYSICS_CONSTANTS.NORMAL_BACKWARD_SPEED_LIMIT,
          0.12,
          1
        );

  if (outState) {
    outState.x = x;
    outState.y = y;
    outState.z = z;
    outState.vx = vx;
    outState.vy = vy;
    outState.vz = vz;
    outState.yaw = yaw;
    outState.pitch = pitch;
    outState.roll = roll;
    outState.angularVelX = angularVelX;
    outState.angularVelY = angularVelY;
    outState.angularVelZ = angularVelZ;
    outState.tippedOver = tippedOver;
    outState.steerAngle = steerAngle;
    outState.wheelSpin = wheelSpin;
    outState.grounded = grounded;
    outState.airTime = airTime;
    outState.surface = postQuery.surface;
    outState.onTrack = postQuery.onTrack;
    outState.forwardSpeed = finalForwardSpeed;
    outState.backwardSpeed = finalBackwardSpeed;
    outState.lateralSpeed = finalLateralSpeed;
    outState.totalSpeed = totalSpeed;
    outState.frenzyMode = finalFrenzy.frenzyMode;
    outState.gear = gear;
    outState.gearBoostTimer = gearBoostTimer;
    outState.rpmNorm = rpmNorm;
    outState.handbrakeBlend = handbrakeBlend;
    outState.drifting = drifting;
    outState.rampBoostCooldown = rampBoostCooldown;
    outState.nearestSampleIndex = nearestSampleIndex;
    outState.progress = postQuery.nearestProgress;
    outState.suspensionHeave = suspensionHeave;
    outState.suspensionHeaveVel = suspensionHeaveVel;
    return outState;
  }

  return {
    x,
    y,
    z,
    vx,
    vy,
    vz,
    yaw,
    pitch,
    roll,
    angularVelX,
    angularVelY,
    angularVelZ,
    tippedOver,
    steerAngle,
    wheelSpin,
    grounded,
    airTime,
    surface: postQuery.surface,
    onTrack: postQuery.onTrack,
    forwardSpeed: finalForwardSpeed,
    backwardSpeed: finalBackwardSpeed,
    lateralSpeed: finalLateralSpeed,
    totalSpeed,
    frenzyMode: finalFrenzy.frenzyMode,
    gear,
    gearBoostTimer,
    rpmNorm,
    handbrakeBlend,
    drifting,
    rampBoostCooldown,
    nearestSampleIndex,
    progress: postQuery.nearestProgress,
    wheelCompressions,
    wheelCompressionVels,
    wheelVisualOffsets,
    suspensionHeave,
    suspensionHeaveVel,
  };
}
