import { generateTrackBarriers } from './barriers';
import { SeededRandom } from './prng';
import type {
  BiomeType,
  CheckpointGate,
  MapMode,
  SurfaceQueryResult,
  SurfaceType,
  TrackData,
  TrackProp,
  TrackSample,
} from './types';

interface ControlNode {
  x: number;
  y: number;
  z: number;
  halfWidth: number;
}

interface RampSpec {
  startS: number;
  lipS: number;
  endS: number;
  boostHeight: number;
}

interface SurfaceZone {
  startS: number;
  endS: number;
  surface: SurfaceType;
}

const BIOMES: readonly BiomeType[] = ['canyon', 'alpine', 'highlands', 'coastal'];

function catmullRom(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Deterministic 2D value noise for surrounding low-poly terrain.
 */
function hash2D(ix: number, iz: number, seedHash: number): number {
  let n = (ix * 374761393 + iz * 668265263 + seedHash * 1442695041) | 0;
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function valueNoise2D(x: number, z: number, seedHash: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2D(ix, iz, seedHash);
  const b = hash2D(ix + 1, iz, seedHash);
  const c = hash2D(ix, iz + 1, seedHash);
  const d = hash2D(ix + 1, iz + 1, seedHash);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

export function fbmTerrainNoise(x: number, z: number, seedHash: number): number {
  const n1 = valueNoise2D(x * 0.012, z * 0.012, seedHash) * 2 - 1;
  const n2 = valueNoise2D(x * 0.032 + 17.3, z * 0.032 - 9.1, seedHash + 7) * 2 - 1;
  return n1 * 9.5 + n2 * 3.2;
}

function buildCandidateTrack(seed: string, mode: MapMode, salt: number): TrackData {
  const rng = new SeededRandom(salt === 0 ? seed : `${seed}::v${salt}`);
  const biome = rng.pick(BIOMES);

  // Build 17 control points progressing mostly toward -Z with rich curves, chicanes, and climbs.
  const nodeCount = 17;
  const nodes: ControlNode[] = [];
  let cx = 0;
  let cy = 0;
  let cz = 0;
  // Heading 0 = -Z, positive angle turns toward -X (left), negative turns toward +X (right)
  let heading = 0;

  // Node 0 & 1: Straight opening launch grid facing -Z
  nodes.push({ x: 0, y: 0, z: 12, halfWidth: 8.2 });
  nodes.push({ x: 0, y: 0, z: -48, halfWidth: 8.2 });
  cx = 0;
  cy = 0;
  cz = -48;

  for (let i = 2; i < nodeCount; i++) {
    const progress = i / (nodeCount - 1);
    const stepLen = rng.range(56, 76);

    // Mix sweeping turns, S-chicanes, and tighter hairpins while staying within [-85deg, +85deg] of -Z
    let deltaHeading: number;
    if (i % 4 === 0 && rng.chance(0.75)) {
      // Sharp corner
      deltaHeading = rng.pick([-1, 1]) * rng.range(0.7, 1.15);
    } else if (i % 3 === 1) {
      // S-curve reversal
      deltaHeading = -Math.sign(heading || 1) * rng.range(0.55, 0.95);
    } else {
      // Flowing sweep
      deltaHeading = rng.range(-0.68, 0.68);
    }

    heading = clamp(heading + deltaHeading, -1.48, 1.48);

    // Gentle elevation undulation (kept smooth and climbable)
    let deltaY = rng.range(-5.5, 6.2);
    if (progress > 0.85) {
      deltaY = rng.range(-3.0, 2.0);
    }
    cy = clamp(cy + deltaY, -14, 24);

    cx += -Math.sin(heading) * stepLen;
    cz += -Math.cos(heading) * stepLen;

    const halfWidth = rng.range(7.4, 8.6);
    nodes.push({ x: cx, y: cy, z: cz, halfWidth });
  }

  // Final straight finish run
  const last = nodes[nodes.length - 1];
  nodes.push({
    x: last.x - Math.sin(heading) * 56,
    y: last.y,
    z: last.z - Math.cos(heading) * 56,
    halfWidth: 8.5,
  });

  // Sample spline densely first, then resample at uniform ~2.0m arc-length spacing
  const rawPoints: Array<{ x: number; y: number; z: number; halfWidth: number }> = [];
  const segCount = nodes.length - 1;
  const subPerSeg = 28;
  for (let i = 0; i < segCount; i++) {
    const p0 = nodes[Math.max(0, i - 1)];
    const p1 = nodes[i];
    const p2 = nodes[i + 1];
    const p3 = nodes[Math.min(nodes.length - 1, i + 2)];
    for (let j = 0; j < subPerSeg; j++) {
      const t = j / subPerSeg;
      rawPoints.push({
        x: catmullRom(p0.x, p1.x, p2.x, p3.x, t),
        y: catmullRom(p0.y, p1.y, p2.y, p3.y, t),
        z: catmullRom(p0.z, p1.z, p2.z, p3.z, t),
        halfWidth: p1.halfWidth + (p2.halfWidth - p1.halfWidth) * t,
      });
    }
  }
  const endNode = nodes[nodes.length - 1];
  rawPoints.push({ x: endNode.x, y: endNode.y, z: endNode.z, halfWidth: endNode.halfWidth });

  // Compute cumulative arc length
  const rawS: number[] = [0];
  for (let i = 1; i < rawPoints.length; i++) {
    const dx = rawPoints[i].x - rawPoints[i - 1].x;
    const dy = rawPoints[i].y - rawPoints[i - 1].y;
    const dz = rawPoints[i].z - rawPoints[i - 1].z;
    rawS.push(rawS[i - 1] + Math.hypot(dx, dy, dz));
  }
  const totalLength = rawS[rawS.length - 1];
  const targetStep = 2.0;
  const uniformCount = Math.max(120, Math.round(totalLength / targetStep));

  const baseSamples: Array<{ s: number; x: number; y: number; z: number; halfWidth: number }> = [];
  let rawIdx = 0;
  for (let i = 0; i <= uniformCount; i++) {
    const targetS = (i / uniformCount) * totalLength;
    while (rawIdx < rawS.length - 2 && rawS[rawIdx + 1] < targetS) {
      rawIdx++;
    }
    const segLen = Math.max(1e-5, rawS[rawIdx + 1] - rawS[rawIdx]);
    const alpha = clamp((targetS - rawS[rawIdx]) / segLen, 0, 1);
    const a = rawPoints[rawIdx];
    const b = rawPoints[rawIdx + 1];
    baseSamples.push({
      s: targetS,
      x: a.x + (b.x - a.x) * alpha,
      y: a.y + (b.y - a.y) * alpha,
      z: a.z + (b.z - a.z) * alpha,
      halfWidth: a.halfWidth + (b.halfWidth - a.halfWidth) * alpha,
    });
  }

  // Place 2 or 3 smooth kicker ramps in safe straighter sections
  const rampCount = rng.int(2, 3);
  const ramps: RampSpec[] = [];
  for (let r = 0; r < rampCount; r++) {
    const frac = 0.22 + (r / rampCount) * 0.58 + rng.range(-0.04, 0.04);
    const centerS = frac * totalLength;
    const upLen = rng.range(16, 20);
    const downLen = rng.range(15, 19);
    const boostHeight = rng.range(3.8, 5.2);
    ramps.push({
      startS: centerS - upLen,
      lipS: centerS,
      endS: centerS + downLen,
      boostHeight,
    });
  }

  // Apply ramp elevation offsets smoothly
  for (const pt of baseSamples) {
    for (const ramp of ramps) {
      if (pt.s >= ramp.startS && pt.s <= ramp.lipS) {
        const u = (pt.s - ramp.startS) / (ramp.lipS - ramp.startS);
        // Smooth concave-to-linear launch profile
        pt.y += ramp.boostHeight * Math.pow(u, 1.35);
      } else if (pt.s > ramp.lipS && pt.s <= ramp.endS) {
        const u = (pt.s - ramp.lipS) / (ramp.endS - ramp.lipS);
        // Smooth steep landing chute underneath launch trajectory
        pt.y += ramp.boostHeight * (1 - smoothstep(0, 1, u));
      }
    }
  }

  // Generate coherent surface zones (Asphalt, Dirt, Ice)
  const surfaceZones: SurfaceZone[] = [];
  const startSafeS = 85;
  surfaceZones.push({ startS: 0, endS: startSafeS, surface: 'asphalt' });

  let cursorS = startSafeS;
  while (cursorS < totalLength - 50) {
    const zoneLen = rng.range(95, 175);
    const endS = Math.min(totalLength - 45, cursorS + zoneLen);
    let surface: SurfaceType;
    const roll = rng.next();
    if (biome === 'alpine') {
      surface = roll < 0.35 ? 'ice' : roll < 0.65 ? 'asphalt' : 'dirt';
    } else if (biome === 'canyon') {
      surface = roll < 0.48 ? 'dirt' : roll < 0.85 ? 'asphalt' : 'ice';
    } else if (biome === 'coastal') {
      surface = roll < 0.5 ? 'asphalt' : roll < 0.78 ? 'dirt' : 'ice';
    } else {
      surface = roll < 0.42 ? 'asphalt' : roll < 0.78 ? 'dirt' : 'ice';
    }
    // Avoid back-to-back identical surface
    const prev = surfaceZones[surfaceZones.length - 1];
    if (prev && prev.surface === surface) {
      surface = surface === 'asphalt' ? 'dirt' : 'asphalt';
    }
    surfaceZones.push({ startS: cursorS, endS, surface });
    cursorS = endS;
  }
  surfaceZones.push({ startS: cursorS, endS: totalLength + 10, surface: 'asphalt' });

  const getSurfaceAtS = (s: number): SurfaceType => {
    for (const z of surfaceZones) {
      if (s >= z.startS && s < z.endS) return z.surface;
    }
    return 'asphalt';
  };

  // Build final TrackSamples with tangents, right vectors, normals, and ramp flags
  const samples: TrackSample[] = [];
  const surfaceCounts: Record<SurfaceType, number> = { asphalt: 0, dirt: 0, ice: 0 };

  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (let i = 0; i < baseSamples.length; i++) {
    const prev = baseSamples[Math.max(0, i - 1)];
    const cur = baseSamples[i];
    const next = baseSamples[Math.min(baseSamples.length - 1, i + 1)];

    let tx = next.x - prev.x;
    let ty = next.y - prev.y;
    let tz = next.z - prev.z;
    const tLen = Math.hypot(tx, ty, tz) || 1;
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;

    // Horizontal right vector: normalize((-tz, 0, tx)) -> wait:
    // If tangent is (0, 0, -1), forward x up(0,1,0) = (0,0,-1) x (0,1,0) = (1, 0, 0) -> (-tz, 0, tx) = (1, 0, 0). Correct!
    const hLen = Math.hypot(tx, tz) || 1;
    const rx = -tz / hLen;
    const rz = tx / hLen;

    // Surface normal = right x tangent (pointing up)
    // right = (rx, 0, rz), tangent = (tx, ty, tz)
    // right x tangent = (0*tz - rz*ty, rz*tx - rx*tz, rx*ty - 0*tx)
    let nx = -rz * ty;
    let ny = rz * tx - rx * tz;
    let nz = rx * ty;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;
    if (ny < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }

    let isRamp = false;
    let isRampLip = false;
    for (const ramp of ramps) {
      if (cur.s >= ramp.startS && cur.s <= ramp.lipS) {
        isRamp = true;
        if (cur.s >= ramp.lipS - 3.2) {
          isRampLip = true;
        }
      }
    }

    const surface = isRamp ? 'asphalt' : getSurfaceAtS(cur.s);
    surfaceCounts[surface]++;

    // Place guardrails on sharper turns or elevated bridges
    const curvature =
      i > 1 && i < baseSamples.length - 2
        ? Math.abs(
            (next.x - cur.x) * (cur.z - prev.z) - (next.z - cur.z) * (cur.x - prev.x)
          )
        : 0;
    const hasGuardrail = cur.y > 10 || curvature > 0.25;

    minX = Math.min(minX, cur.x - cur.halfWidth);
    maxX = Math.max(maxX, cur.x + cur.halfWidth);
    minZ = Math.min(minZ, cur.z - cur.halfWidth);
    maxZ = Math.max(maxZ, cur.z + cur.halfWidth);
    minY = Math.min(minY, cur.y);
    maxY = Math.max(maxY, cur.y);

    samples.push({
      index: i,
      s: cur.s,
      t: totalLength > 0 ? cur.s / totalLength : 0,
      x: cur.x,
      y: cur.y,
      z: cur.z,
      tx,
      ty,
      tz,
      rx,
      rz,
      nx,
      ny,
      nz,
      halfWidth: cur.halfWidth,
      surface,
      isRamp,
      isRampLip,
      hasGuardrail,
    });
  }

  const makeGate = (idx: number, sampleIdx: number): CheckpointGate => {
    const s = samples[sampleIdx];
    // At yaw = 0, forward = (0, 0, -1). Since forward = (-sin(yaw), 0, -cos(yaw)),
    // yaw = atan2(-tx, -tz)
    const yaw = Math.atan2(-s.tx, -s.tz);
    return {
      index: idx,
      sampleIndex: sampleIdx,
      s: s.s,
      x: s.x,
      y: s.y,
      z: s.z,
      tx: s.tx,
      tz: s.tz,
      rx: s.rx,
      rz: s.rz,
      yaw,
      halfWidth: s.halfWidth,
    };
  };

  // Start gate near beginning (sample ~10 so car spawns behind or right at start line at s ~16m)
  const startSampleIdx = Math.min(samples.length - 1, Math.round(14 / targetStep));
  const finishSampleIdx = Math.max(startSampleIdx + 20, samples.length - 12);
  const startGate = makeGate(-1, startSampleIdx);
  const finishGate = makeGate(999, finishSampleIdx);

  // 6 evenly spaced ordered checkpoints between start and finish
  const checkpointCount = 6;
  const checkpoints: CheckpointGate[] = [];
  for (let c = 0; c < checkpointCount; c++) {
    const frac = (c + 1) / (checkpointCount + 1);
    const sIdx = Math.round(startSampleIdx + frac * (finishSampleIdx - startSampleIdx));
    checkpoints.push(makeGate(c, sIdx));
  }

  // Generate scattered low-poly props outside track width (all discrete & indestructible)
  const props: TrackProp[] = [];
  const propKinds: Array<'tree' | 'rock' | 'cactus' | 'pillar'> =
    biome === 'canyon'
      ? ['cactus', 'rock', 'pillar']
      : biome === 'alpine'
        ? ['tree', 'rock']
        : ['tree', 'rock'];

  for (let i = 4; i < samples.length - 4; i += 6) {
    const s = samples[i];
    for (const side of [-1, 1]) {
      if (!rng.chance(0.68)) continue;
      const distFromCenter = s.halfWidth + rng.range(7.5, 42);
      const px = s.x + s.rx * side * distFromCenter + rng.range(-4, 4);
      const pz = s.z + s.rz * side * distFromCenter + rng.range(-4, 4);

      // Ensure prop isn't near any other track sample
      let tooClose = false;
      for (let j = 0; j < samples.length; j += 4) {
        const sj = samples[j];
        const d2 = (px - sj.x) ** 2 + (pz - sj.z) ** 2;
        if (d2 < (sj.halfWidth + 5.5) ** 2) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      const py = computeTerrainHeight(px, pz, samples, hashSeedNum(seed));
      props.push({
        kind: rng.pick(propKinds),
        x: px,
        y: py,
        z: pz,
        scale: rng.range(0.85, 1.45),
        rotY: rng.range(0, Math.PI * 2),
        colorVariant: rng.next(),
      });
    }
  }

  const barriers = generateTrackBarriers(samples);

  const seedHash = hashSeedNum(seed);
  const candidate: TrackData = {
    seed,
    seedHash,
    mode,
    biome,
    totalLength,
    samples,
    checkpoints,
    startGate,
    finishGate,
    barriers,
    props,
    bounds: { minX, maxX, minZ, maxZ, minY, maxY },
    validation: {
      valid: true,
      minClearance: 999,
      maxSlopeDeg: 0,
      rampCount: ramps.length,
      surfaceCounts,
    },
  };

  candidate.validation = validateTrack(candidate);
  return candidate;
}

function hashSeedNum(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/**
 * Validates track geometry: no overlapping segments, climbable slopes,
 * ordered checkpoints, and continuous connectivity.
 */
export function validateTrack(track: TrackData): TrackData['validation'] {
  const { samples, checkpoints, startGate, finishGate } = track;
  let minClearance = Infinity;
  let maxSlopeDeg = 0;

  // Check self-intersection / minimum clearance between non-adjacent samples (> 28m apart in arc length)
  for (let i = 0; i < samples.length; i += 2) {
    const a = samples[i];
    const slopeDeg = Math.asin(clamp(Math.abs(a.ty), 0, 1)) * (180 / Math.PI);
    if (slopeDeg > maxSlopeDeg) maxSlopeDeg = slopeDeg;

    for (let j = i + 16; j < samples.length; j += 2) {
      const b = samples[j];
      const dist = Math.hypot(a.x - b.x, a.z - b.z);
      const requiredClearance = a.halfWidth + b.halfWidth + 4.0;
      const margin = dist - requiredClearance;
      if (margin < minClearance) minClearance = margin;
    }
  }

  // Check checkpoints are strictly ordered and within track bounds
  let ordered = checkpoints.length >= 4 && startGate.sampleIndex < finishGate.sampleIndex;
  let prevIdx = startGate.sampleIndex;
  for (const cp of checkpoints) {
    if (cp.sampleIndex <= prevIdx || cp.sampleIndex >= finishGate.sampleIndex) {
      ordered = false;
      break;
    }
    prevIdx = cp.sampleIndex;
  }

  const rampCount = samples.filter((s) => s.isRampLip).length;
  const surfaceCounts: Record<SurfaceType, number> = { asphalt: 0, dirt: 0, ice: 0 };
  for (const s of samples) {
    surfaceCounts[s.surface]++;
  }

  const valid =
    ordered &&
    samples.length >= 60 &&
    minClearance > 0 &&
    maxSlopeDeg <= 34;

  return {
    valid,
    minClearance: Number.isFinite(minClearance) ? minClearance : 0,
    maxSlopeDeg,
    rampCount,
    surfaceCounts,
  };
}

/**
 * Generates a deterministic, validated TrackData from any seed string.
 */
export function generateTrack(seed: string, mode: MapMode = 'seeded'): TrackData {
  const cleanSeed = seed.trim() || 'SWERVELINE-01';
  let best: TrackData | null = null;
  for (let attempt = 0; attempt < 8; attempt++) {
    const candidate = buildCandidateTrack(cleanSeed, mode, attempt);
    if (!best || candidate.validation.minClearance > best.validation.minClearance) {
      best = candidate;
    }
    if (candidate.validation.valid) {
      return candidate;
    }
  }
  return best!;
}

/**
 * Computes continuous terrain elevation at any (x, z) world coordinate,
 * blending smoothly from the nearest roadbed elevation into rolling hills outside the track.
 */
export function computeTerrainHeight(
  x: number,
  z: number,
  samples: TrackSample[],
  seedHash: number
): number {
  let bestDistSq = Infinity;
  let nearest = samples[0];
  for (let i = 0; i < samples.length; i += 2) {
    const s = samples[i];
    const d2 = (x - s.x) ** 2 + (z - s.z) ** 2;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      nearest = s;
    }
  }
  // Refine locally
  const start = Math.max(0, nearest.index - 2);
  const end = Math.min(samples.length - 1, nearest.index + 2);
  for (let i = start; i <= end; i++) {
    const s = samples[i];
    const d2 = (x - s.x) ** 2 + (z - s.z) ** 2;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      nearest = s;
    }
  }

  const dist = Math.sqrt(bestDistSq);
  const roadEdge = nearest.halfWidth + 2.5;
  const blend = smoothstep(roadEdge, roadEdge + 26, dist);
  const noiseH = fbmTerrainNoise(x, z, seedHash);
  // Keep off-road hills slightly below road level near edge, rising further away
  const offroadY = nearest.y - 1.2 + noiseH * blend;
  return nearest.y * (1 - blend) + offroadY * blend;
}

/**
 * Zero-allocation spatial query writing into caller-provided `out` buffer.
 */
export function sampleTrackAtInto(
  track: TrackData,
  x: number,
  z: number,
  hintIndex: number | undefined,
  out: SurfaceQueryResult
): SurfaceQueryResult {
  const samples = track.samples;
  let bestIdx = 0;
  let bestDistSq = Infinity;

  if (hintIndex !== undefined && hintIndex >= 0 && hintIndex < samples.length) {
    const lo = Math.max(0, hintIndex - 22);
    const hi = Math.min(samples.length - 1, hintIndex + 22);
    for (let i = lo; i <= hi; i++) {
      const s = samples[i];
      const dx = x - s.x;
      const dz = z - s.z;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
  }

  // Fallback full scan if far from hint or no hint
  if (bestDistSq > 900) {
    bestDistSq = Infinity;
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      const dx = x - s.x;
      const dz = z - s.z;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestIdx = i;
      }
    }
  }

  // Project onto segment [bestIdx, nextIdx] for smooth continuous height & normal
  const aIdx = Math.min(bestIdx, samples.length - 2);
  const a = samples[aIdx];
  const b = samples[aIdx + 1];
  const abx = b.x - a.x;
  const abz = b.z - a.z;
  const abLenSq = abx * abx + abz * abz || 1;
  const segT = clamp(((x - a.x) * abx + (z - a.z) * abz) / abLenSq, 0, 1);

  const cx = a.x + abx * segT;
  const cy = a.y + (b.y - a.y) * segT;
  const cz = a.z + abz * segT;
  const rx = a.rx + (b.rx - a.rx) * segT;
  const rz = a.rz + (b.rz - a.rz) * segT;
  let nx = a.nx + (b.nx - a.nx) * segT;
  let ny = a.ny + (b.ny - a.ny) * segT;
  let nz = a.nz + (b.nz - a.nz) * segT;
  const halfWidth = a.halfWidth + (b.halfWidth - a.halfWidth) * segT;

  const lateralOffset = (x - cx) * rx + (z - cz) * rz;
  const absLat = Math.abs(lateralOffset);
  const onTrack = absLat <= halfWidth;

  let groundY = cy;
  let surface: SurfaceType = a.surface;

  if (!onTrack) {
    // Off-road surface behaves like dirt (or ice in alpine biome outside roadbed)
    surface = track.biome === 'alpine' ? 'ice' : 'dirt';
    const seedHash = track.seedHash ?? hashSeedNum(track.seed);
    const shoulderBlend = smoothstep(halfWidth, halfWidth + 18, absLat);
    groundY =
      cy -
      0.35 * shoulderBlend +
      fbmTerrainNoise(x, z, seedHash) * shoulderBlend * 0.85;
    nx = 0;
    ny = 1;
    nz = 0;
  }

  const hasGuardrail = a.hasGuardrail || b.hasGuardrail;

  out.groundY = groundY;
  out.nx = nx;
  out.ny = ny;
  out.nz = nz;
  out.surface = surface;
  out.onTrack = onTrack;
  out.isRamp = onTrack && (a.isRamp || b.isRamp);
  out.isRampLip = onTrack && (a.isRampLip || b.isRampLip);
  out.nearestSampleIndex = bestIdx;
  out.nearestProgress = a.t + (b.t - a.t) * segT;
  out.lateralOffset = lateralOffset;
  out.wallPushX = 0;
  out.wallPushZ = 0;
  out.hasGuardrail = hasGuardrail;
  return out;
}

/**
 * Fast spatial query for vehicle-to-track and off-road terrain collision.
 */
export function sampleTrackAt(
  track: TrackData,
  x: number,
  z: number,
  hintIndex?: number
): SurfaceQueryResult {
  return sampleTrackAtInto(track, x, z, hintIndex, {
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
  });
}
