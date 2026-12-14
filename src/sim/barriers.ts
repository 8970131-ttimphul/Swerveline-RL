import type { BarrierObject, TrackSample } from './types';

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export const BARRIER_CONSTANTS = {
  HALF_WIDTH: 0.22,
  HALF_HEIGHT: 0.42,
  HALF_LENGTH: 1.95,
  SHOULDER_OFFSET: 0.22,
  CAR_RADIUS: 1.05,
  KNOCK_IMPACT_THRESHOLD: 24.0,
  GRAVITY: 32.0,
} as const;

/**
 * Generates independent barrier objects along flagged track turns and elevated bridges.
 */
export function generateTrackBarriers(samples: TrackSample[]): BarrierObject[] {
  const barriers: BarrierObject[] = [];
  for (let i = 1; i < samples.length - 1; i += 2) {
    const s = samples[i];
    if (!s.hasGuardrail) continue;
    const yaw = Math.atan2(-s.tx, -s.tz);
    for (const side of [-1, 1] as const) {
      const x = s.x + s.rx * side * (s.halfWidth + BARRIER_CONSTANTS.SHOULDER_OFFSET);
      const y = s.y;
      const z = s.z + s.rz * side * (s.halfWidth + BARRIER_CONSTANTS.SHOULDER_OFFSET);
      barriers.push({
        id: `barrier_${i}_${side === -1 ? 'L' : 'R'}`,
        sampleIndex: i,
        side,
        homeX: x,
        homeY: y,
        homeZ: z,
        homeYaw: yaw,
        x,
        y,
        z,
        vx: 0,
        vy: 0,
        vz: 0,
        yaw,
        pitch: 0,
        roll: 0,
        angularVelY: 0,
        angularVelZ: 0,
        halfWidth: BARRIER_CONSTANTS.HALF_WIDTH,
        halfHeight: BARRIER_CONSTANTS.HALF_HEIGHT,
        halfLength: BARRIER_CONSTANTS.HALF_LENGTH,
        knocked: false,
      });
    }
  }
  return barriers;
}

/**
 * Creates a fresh mutable copy of track barriers reset to their home poses.
 */
export function cloneBarriers(barriers: readonly BarrierObject[]): BarrierObject[] {
  return barriers.map((b) => ({
    ...b,
    x: b.homeX,
    y: b.homeY,
    z: b.homeZ,
    vx: 0,
    vy: 0,
    vz: 0,
    yaw: b.homeYaw,
    pitch: 0,
    roll: 0,
    angularVelY: 0,
    angularVelZ: 0,
    knocked: false,
  }));
}

export interface CarBarrierCollisionResult {
  x: number;
  z: number;
  vx: number;
  vz: number;
  hitCount: number;
  knockedCount: number;
}

const BARRIER_CELL_SIZE = 16;

interface StaticBarrierGrid {
  cells: Map<number, BarrierObject[]>;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

const staticGridCache = new WeakMap<readonly BarrierObject[], StaticBarrierGrid>();

function cellKey(cx: number, cz: number): number {
  return ((cx + 32768) << 16) | ((cz + 32768) & 0xffff);
}

function getStaticBarrierGrid(barriers: readonly BarrierObject[]): StaticBarrierGrid {
  let grid = staticGridCache.get(barriers);
  if (grid) return grid;

  const cells = new Map<number, BarrierObject[]>();
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < barriers.length; i++) {
    const b = barriers[i];
    if (b.homeX < minX) minX = b.homeX;
    if (b.homeX > maxX) maxX = b.homeX;
    if (b.homeZ < minZ) minZ = b.homeZ;
    if (b.homeZ > maxZ) maxZ = b.homeZ;
    const reach = b.halfLength + b.halfWidth + 2.0;
    const cx0 = Math.floor((b.homeX - reach) / BARRIER_CELL_SIZE);
    const cx1 = Math.floor((b.homeX + reach) / BARRIER_CELL_SIZE);
    const cz0 = Math.floor((b.homeZ - reach) / BARRIER_CELL_SIZE);
    const cz1 = Math.floor((b.homeZ + reach) / BARRIER_CELL_SIZE);
    for (let cx = cx0; cx <= cx1; cx++) {
      for (let cz = cz0; cz <= cz1; cz++) {
        const key = cellKey(cx, cz);
        let list = cells.get(key);
        if (!list) {
          list = [];
          cells.set(key, list);
        }
        list.push(b);
      }
    }
  }

  grid = { cells, minX, maxX, minZ, maxZ };
  staticGridCache.set(barriers, grid);
  return grid;
}

/**
 * Resolves 3D-bounded oriented-box collisions between the player car and each
 * individual BarrierObject using a cached 2D spatial bucket for static barriers.
 */
export function resolveCarBarrierCollisions(
  car: {
    x: number;
    y: number;
    z: number;
    vx: number;
    vz: number;
    frenzyMode?: boolean;
  },
  barriers: BarrierObject[],
  carRadius: number = BARRIER_CONSTANTS.CAR_RADIUS
): CarBarrierCollisionResult {
  let { x, z, vx, vz } = car;
  let hitCount = 0;
  const knockedCount = 0;
  if (barriers.length === 0) {
    return { x, z, vx, vz, hitCount, knockedCount };
  }

  const grid = getStaticBarrierGrid(barriers);
  const pad = BARRIER_CONSTANTS.HALF_LENGTH + carRadius + 1.0;
  if (x < grid.minX - pad || x > grid.maxX + pad || z < grid.minZ - pad || z > grid.maxZ + pad) {
    return { x, z, vx, vz, hitCount, knockedCount };
  }

  const cx = Math.floor(x / BARRIER_CELL_SIZE);
  const cz = Math.floor(z / BARRIER_CELL_SIZE);
  const candidates = grid.cells.get(cellKey(cx, cz));
  if (!candidates || candidates.length === 0) {
    return { x, z, vx, vz, hitCount, knockedCount };
  }

  const carBottom = car.y;
  const carTop = car.y + 1.4;

  for (let i = 0; i < candidates.length; i++) {
    const b = candidates[i];
    if (b.knocked) continue;

    // Fast horizontal broad-phase check
    const maxReach = b.halfLength + b.halfWidth + carRadius + 0.5;
    if (Math.abs(x - b.x) > maxReach || Math.abs(z - b.z) > maxReach) {
      continue;
    }

    // Vertical overlap check (allows jumping cleanly over barriers off ramps)
    const barBottom = b.y - 0.35;
    const barTop = b.y + b.halfHeight * 2 + 0.35;
    if (carBottom > barTop || carTop < barBottom) {
      continue;
    }

    // Transform car offset into barrier's local (right, forward) frame
    const rx = Math.cos(b.yaw);
    const rz = -Math.sin(b.yaw);
    const fx = -Math.sin(b.yaw);
    const fz = -Math.cos(b.yaw);

    const dx = x - b.x;
    const dz = z - b.z;
    const lx = dx * rx + dz * rz;
    const lz = dx * fx + dz * fz;

    const clampedX = clamp(lx, -b.halfWidth, b.halfWidth);
    const clampedZ = clamp(lz, -b.halfLength, b.halfLength);
    const diffX = lx - clampedX;
    const diffZ = lz - clampedZ;
    const distSq = diffX * diffX + diffZ * diffZ;

    if (distSq >= carRadius * carRadius) {
      continue;
    }

    let localNx: number;
    let localNz: number;
    let penetration: number;

    if (distSq > 1e-8) {
      const dist = Math.sqrt(distSq);
      localNx = diffX / dist;
      localNz = diffZ / dist;
      penetration = carRadius - dist;
    } else {
      // Car center inside barrier box: push out along nearest box face
      const penX = b.halfWidth - Math.abs(lx);
      const penZ = b.halfLength - Math.abs(lz);
      if (penX <= penZ) {
        localNx = lx >= 0 ? 1 : -1;
        localNz = 0;
        penetration = carRadius + penX;
      } else {
        localNx = 0;
        localNz = lz >= 0 ? 1 : -1;
        penetration = carRadius + penZ;
      }
    }

    const nx = localNx * rx + localNz * fx;
    const nz = localNx * rz + localNz * fz;

    x += nx * penetration;
    z += nz * penetration;
    hitCount++;

    const vn = vx * nx + vz * nz;
    if (vn < 0) {
      vx -= 1.25 * vn * nx;
      vz -= 1.25 * vn * nz;
      vx *= 0.92;
      vz *= 0.92;
    }
  }

  return { x, z, vx, vz, hitCount, knockedCount };
}

/**
 * Advances dynamic motion for any knocked barrier objects.
 */
export function stepBarriers(
  barriers: BarrierObject[],
  dt: number,
  getGroundY?: (x: number, z: number, hintIdx: number) => number
): void {
  for (let i = 0; i < barriers.length; i++) {
    const b = barriers[i];
    if (!b.knocked) continue;

    const speedSq = b.vx * b.vx + b.vy * b.vy + b.vz * b.vz;
    const angSq = b.angularVelY * b.angularVelY + b.angularVelZ * b.angularVelZ;
    const groundY = getGroundY
      ? getGroundY(b.x, b.z, b.sampleIndex)
      : b.homeY - 0.35;

    if (b.y <= groundY + 0.05 && speedSq < 0.08 && angSq < 0.08) {
      b.vx = 0;
      b.vy = 0;
      b.vz = 0;
      b.angularVelY = 0;
      b.angularVelZ = 0;
      continue;
    }

    b.vy -= BARRIER_CONSTANTS.GRAVITY * dt;
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    b.z += b.vz * dt;
    b.yaw += b.angularVelY * dt;
    b.roll += b.angularVelZ * dt;

    if (b.y <= groundY) {
      b.y = groundY;
      if (b.vy < -2.2) {
        b.vy = -b.vy * 0.32;
      } else {
        b.vy = 0;
      }
      const friction = Math.exp(-4.5 * dt);
      b.vx *= friction;
      b.vz *= friction;
      b.angularVelY *= friction;
      b.angularVelZ *= friction;
    } else {
      const airDrag = Math.exp(-0.25 * dt);
      b.vx *= airDrag;
      b.vz *= airDrag;
    }
  }
}
