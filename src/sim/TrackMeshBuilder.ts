import * as THREE from 'three';
import { computeTerrainHeight } from './trackGen';
import type { BiomeType, CheckpointGate, SurfaceType, TrackData } from './types';

export interface BiomePalette {
  skyColor: number;
  fogColor: number;
  terrainBase: number;
  terrainPeak: number;
  foliageA: number;
  foliageB: number;
  rockColor: number;
}

export const BIOME_PALETTES: Record<BiomeType, BiomePalette> = {
  canyon: {
    skyColor: 0xfde68a,
    fogColor: 0xfcd34d,
    terrainBase: 0xd97757,
    terrainPeak: 0xb45309,
    foliageA: 0x3f6212,
    foliageB: 0x4d7c0f,
    rockColor: 0x9a3412,
  },
  alpine: {
    skyColor: 0xbae6fd,
    fogColor: 0xe0f2fe,
    terrainBase: 0xe2e8f0,
    terrainPeak: 0x64748b,
    foliageA: 0x166534,
    foliageB: 0x15803d,
    rockColor: 0x475569,
  },
  highlands: {
    skyColor: 0x93c5fd,
    fogColor: 0xdbeafe,
    terrainBase: 0x4ade80,
    terrainPeak: 0x15803d,
    foliageA: 0x14532d,
    foliageB: 0x16a34a,
    rockColor: 0x64748b,
  },
  coastal: {
    skyColor: 0x7dd3fc,
    fogColor: 0xe0f2fe,
    terrainBase: 0xf3d59b,
    terrainPeak: 0x65a30d,
    foliageA: 0x15803d,
    foliageB: 0x22c55e,
    rockColor: 0x78716c,
  },
};

export interface BuiltTrackScene {
  group: THREE.Group;
  palette: BiomePalette;
  checkpointBeacons: THREE.MeshStandardMaterial[];
  dispose: () => void;
}

function makeSurfaceTexture(
  surface: SurfaceType,
  maxAnisotropy: number
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;

  if (surface === 'asphalt') {
    ctx.fillStyle = '#334155';
    ctx.fillRect(0, 0, 256, 256);
    // Subtle organic road grain
    for (let i = 0; i < 1800; i++) {
      const h1 = Math.sin(i * 12.9898) * 43758.5453;
      const h2 = Math.sin(i * 78.233 + 1.7) * 24634.6345;
      const x = Math.floor((h1 - Math.floor(h1)) * 256);
      const y = Math.floor((h2 - Math.floor(h2)) * 256);
      ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.035)' : 'rgba(15,23,42,0.12)';
      ctx.fillRect(x, y, 2, 2);
    }
    // Red/white edge curbs
    for (let y = 0; y < 256; y += 32) {
      ctx.fillStyle = (y / 32) % 2 === 0 ? '#ef4444' : '#f8fafc';
      ctx.fillRect(0, y, 16, 32);
      ctx.fillRect(240, y, 16, 32);
    }
    // Dashed center line
    ctx.fillStyle = 'rgba(248, 250, 252, 0.82)';
    ctx.fillRect(124, 16, 8, 96);
    ctx.fillRect(124, 144, 8, 96);
  } else if (surface === 'dirt') {
    ctx.fillStyle = '#a16207';
    ctx.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 1800; i++) {
      const h1 = Math.sin(i * 19.313) * 37192.231;
      const h2 = Math.sin(i * 91.117 + 4.3) * 19481.771;
      const x = Math.floor((h1 - Math.floor(h1)) * 256);
      const y = Math.floor((h2 - Math.floor(h2)) * 256);
      ctx.fillStyle = i % 3 === 0 ? 'rgba(120,53,15,0.2)' : 'rgba(253,224,71,0.08)';
      ctx.fillRect(x, y, 4, 3);
    }
    // Tire groove tracks
    ctx.fillStyle = 'rgba(92, 46, 12, 0.25)';
    ctx.fillRect(62, 0, 24, 256);
    ctx.fillRect(170, 0, 24, 256);
    // Edge markers
    ctx.fillStyle = '#ca8a04';
    ctx.fillRect(0, 0, 12, 256);
    ctx.fillRect(244, 0, 12, 256);
  } else {
    // Ice
    ctx.fillStyle = '#bae6fd';
    ctx.fillRect(0, 0, 256, 256);
    ctx.strokeStyle = 'rgba(255,255,255,0.55)';
    ctx.lineWidth = 2;
    for (let i = 0; i < 16; i++) {
      ctx.beginPath();
      ctx.moveTo((i * 47) % 256, 0);
      ctx.lineTo(((i * 47) + 90) % 256, 256);
      ctx.stroke();
    }
    ctx.fillStyle = '#0284c7';
    ctx.fillRect(0, 0, 12, 256);
    ctx.fillRect(244, 0, 12, 256);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function makeBannerTexture(label: string, checkered: boolean, bgHex: string): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, 512, 128);

  if (checkered) {
    for (let x = 0; x < 512; x += 32) {
      for (let y = 0; y < 128; y += 32) {
        ctx.fillStyle = ((x / 32 + y / 32) % 2 === 0) ? '#f8fafc' : '#0f172a';
        ctx.fillRect(x, y, 32, 32);
      }
    }
    ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
    ctx.fillRect(140, 24, 232, 80);
  }

  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 54px "Chakra Petch", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, 256, 66);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildGateMesh(
  gate: CheckpointGate,
  kind: 'start' | 'checkpoint' | 'finish',
  disposables: { dispose: () => void }[],
  beaconMats: THREE.MeshStandardMaterial[]
): THREE.Group {
  const group = new THREE.Group();
  group.position.set(gate.x, gate.y, gate.z);
  group.rotation.y = gate.yaw;

  const span = gate.halfWidth * 2 + 1.2;
  const pillarH = kind === 'checkpoint' ? 5.6 : 6.4;

  const pillarMat = new THREE.MeshStandardMaterial({
    color: kind === 'finish' ? 0xf8fafc : kind === 'start' ? 0x1e293b : 0x334155,
    roughness: 0.45,
    metalness: 0.4,
  });
  disposables.push(pillarMat);

  const pillarGeo = new THREE.BoxGeometry(0.8, pillarH, 0.8);
  disposables.push(pillarGeo);
  const leftP = new THREE.Mesh(pillarGeo, pillarMat);
  leftP.position.set(-span * 0.5, pillarH * 0.5, 0);
  leftP.castShadow = true;
  const rightP = new THREE.Mesh(pillarGeo, pillarMat);
  rightP.position.set(span * 0.5, pillarH * 0.5, 0);
  rightP.castShadow = true;
  group.add(leftP, rightP);

  if (kind === 'checkpoint') {
    const beaconMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.85,
      roughness: 0.25,
    });
    beaconMats.push(beaconMat);
    disposables.push(beaconMat);

    const beamGeo = new THREE.BoxGeometry(span + 0.8, 0.6, 0.6);
    const beam = new THREE.Mesh(beamGeo, beaconMat);
    beam.position.set(0, pillarH, 0);
    const stripGeo = new THREE.BoxGeometry(0.24, pillarH * 0.82, 0.9);
    const stripL = new THREE.Mesh(stripGeo, beaconMat);
    stripL.position.set(-span * 0.5, pillarH * 0.5, 0);
    const stripR = new THREE.Mesh(stripGeo, beaconMat);
    stripR.position.set(span * 0.5, pillarH * 0.5, 0);
    group.add(beam, stripL, stripR);
    disposables.push(beamGeo, stripGeo);
  } else {
    const bannerTex = makeBannerTexture(
      kind === 'start' ? 'START' : 'FINISH',
      true,
      '#0f172a'
    );
    const bannerMat = new THREE.MeshStandardMaterial({
      map: bannerTex,
      roughness: 0.4,
    });
    const bannerGeo = new THREE.BoxGeometry(span + 0.8, 1.85, 0.55);
    const banner = new THREE.Mesh(bannerGeo, bannerMat);
    banner.position.set(0, pillarH - 0.3, 0);
    banner.castShadow = true;
    group.add(banner);
    disposables.push(bannerTex, bannerMat, bannerGeo);
  }

  return group;
}

export function buildTrackScene(
  track: TrackData,
  maxAnisotropy: number
): BuiltTrackScene {
  const group = new THREE.Group();
  const palette = BIOME_PALETTES[track.biome];
  const disposables: { dispose: () => void }[] = [];
  const checkpointBeacons: THREE.MeshStandardMaterial[] = [];

  // 1. Build Road Ribbon split into surface groups (asphalt, dirt, ice)
  const samples = track.samples;
  const surfaceMaterials: Record<SurfaceType, THREE.MeshStandardMaterial> = {
    asphalt: new THREE.MeshStandardMaterial({
      map: makeSurfaceTexture('asphalt', maxAnisotropy),
      roughness: 0.65,
      metalness: 0.05,
    }),
    dirt: new THREE.MeshStandardMaterial({
      map: makeSurfaceTexture('dirt', maxAnisotropy),
      roughness: 0.9,
      metalness: 0.0,
    }),
    ice: new THREE.MeshStandardMaterial({
      map: makeSurfaceTexture('ice', maxAnisotropy),
      roughness: 0.14,
      metalness: 0.18,
    }),
  };
  Object.values(surfaceMaterials).forEach((m) => {
    disposables.push(m);
    if (m.map) disposables.push(m.map);
  });

  // Build vertex buffers for road top surface + side embankment skirt
  const positions: number[] = [];
  const uvs: number[] = [];
  const surfaceBuckets: Record<SurfaceType, number[]> = {
    asphalt: [],
    dirt: [],
    ice: [],
  };

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const hw = s.halfWidth;
    // Left edge, Right edge (slightly raised 0.06m above terrain baseline for crisp ground clearance)
    positions.push(
      s.x - s.rx * hw,
      s.y + 0.06,
      s.z - s.rz * hw,
      s.x + s.rx * hw,
      s.y + 0.06,
      s.z + s.rz * hw
    );
    const vCoord = s.s / 14;
    uvs.push(0, vCoord, 1, vCoord);
  }

  for (let i = 0; i < samples.length - 1; i++) {
    const v0 = i * 2;
    const v1 = v0 + 1;
    const v2 = v0 + 2;
    const v3 = v0 + 3;
    const surf = samples[i].surface;
    surfaceBuckets[surf].push(v0, v1, v2, v1, v3, v2);
  }

  const roadGeo = new THREE.BufferGeometry();
  roadGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  roadGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));

  const allIndices: number[] = [];
  const surfaceOrder: SurfaceType[] = ['asphalt', 'dirt', 'ice'];
  const roadMats: THREE.Material[] = [];
  surfaceOrder.forEach((surf, matIdx) => {
    const bucket = surfaceBuckets[surf];
    if (bucket.length > 0) {
      const start = allIndices.length;
      allIndices.push(...bucket);
      roadGeo.addGroup(start, bucket.length, matIdx);
    }
    roadMats.push(surfaceMaterials[surf]);
  });
  roadGeo.setIndex(allIndices);
  roadGeo.computeVertexNormals();

  const roadMesh = new THREE.Mesh(roadGeo, roadMats);
  roadMesh.receiveShadow = true;
  group.add(roadMesh);
  disposables.push(roadGeo);

  // 2. Roadbed side embankments & guardrails
  const skirtPos: number[] = [];
  const skirtIdx: number[] = [];
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const hw = s.halfWidth;
    const outer = hw + 2.6;
    skirtPos.push(
      s.x - s.rx * outer, s.y - 2.4, s.z - s.rz * outer,
      s.x - s.rx * hw, s.y + 0.05, s.z - s.rz * hw,
      s.x + s.rx * hw, s.y + 0.05, s.z + s.rz * hw,
      s.x + s.rx * outer, s.y - 2.4, s.z + s.rz * outer
    );
  }
  for (let i = 0; i < samples.length - 1; i++) {
    const a = i * 4;
    const b = a + 4;
    // Left skirt
    skirtIdx.push(a, a + 1, b, a + 1, b + 1, b);
    // Right skirt
    skirtIdx.push(a + 2, a + 3, b + 2, a + 3, b + 3, b + 2);
  }
  const skirtGeo = new THREE.BufferGeometry();
  skirtGeo.setAttribute('position', new THREE.Float32BufferAttribute(skirtPos, 3));
  skirtGeo.setIndex(skirtIdx);
  skirtGeo.computeVertexNormals();
  const skirtMat = new THREE.MeshStandardMaterial({
    color: palette.rockColor,
    roughness: 0.92,
    flatShading: true,
  });
  const skirtMesh = new THREE.Mesh(skirtGeo, skirtMat);
  skirtMesh.receiveShadow = true;
  group.add(skirtMesh);
  disposables.push(skirtGeo, skirtMat);

  // 3. Glowing boost chevron strips on ramps
  const rampStripMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    emissive: 0xf59e0b,
    emissiveIntensity: 0.95,
    roughness: 0.2,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });
  const rampStripGeo = new THREE.BoxGeometry(4.2, 0.08, 1.4);
  disposables.push(rampStripMat, rampStripGeo);

  const rampSamples = samples.filter((s, idx) => s.isRamp && idx % 2 === 0);
  if (rampSamples.length > 0) {
    const rampInst = new THREE.InstancedMesh(
      rampStripGeo,
      rampStripMat,
      rampSamples.length
    );
    const dummy = new THREE.Object3D();
    rampSamples.forEach((s, idx) => {
      dummy.position.set(s.x, s.y + 0.12, s.z);
      dummy.rotation.set(0, Math.atan2(-s.tx, -s.tz), 0);
      dummy.rotateX(Math.asin(Math.max(-0.5, Math.min(0.5, s.ty))));
      dummy.updateMatrix();
      rampInst.setMatrixAt(idx, dummy.matrix);
    });
    rampInst.instanceMatrix.needsUpdate = true;
    rampInst.computeBoundingSphere();
    group.add(rampInst);
  }

  // 4. Gates: Start, Checkpoints, Finish
  group.add(buildGateMesh(track.startGate, 'start', disposables, checkpointBeacons));
  for (const cp of track.checkpoints) {
    group.add(buildGateMesh(cp, 'checkpoint', disposables, checkpointBeacons));
  }
  group.add(buildGateMesh(track.finishGate, 'finish', disposables, checkpointBeacons));

  // 5. Continuous Low-Poly Terrain Ground Mesh
  const margin = 240;
  const minX = track.bounds.minX - margin;
  const maxX = track.bounds.maxX + margin;
  const minZ = track.bounds.minZ - margin;
  const maxZ = track.bounds.maxZ + margin;
  const width = maxX - minX;
  const depth = maxZ - minZ;
  const segX = 92;
  const segZ = 92;

  const terrainGeo = new THREE.PlaneGeometry(width, depth, segX, segZ);
  terrainGeo.rotateX(-Math.PI / 2);
  terrainGeo.translate((minX + maxX) * 0.5, 0, (minZ + maxZ) * 0.5);

  const posAttr = terrainGeo.attributes.position;
  const colors = new Float32Array(posAttr.count * 3);
  const cBase = new THREE.Color(palette.terrainBase);
  const cPeak = new THREE.Color(palette.terrainPeak);
  const cWork = new THREE.Color();

  let seedHash = 2166136261;
  for (let i = 0; i < track.seed.length; i++) {
    seedHash ^= track.seed.charCodeAt(i);
    seedHash = Math.imul(seedHash, 16777619);
  }
  seedHash = seedHash >>> 0;

  for (let i = 0; i < posAttr.count; i++) {
    const vx = posAttr.getX(i);
    const vz = posAttr.getZ(i);
    const vy = computeTerrainHeight(vx, vz, samples, seedHash) - 0.28;
    posAttr.setY(i, vy);

    const hT = Math.max(0, Math.min(1, (vy + 10) / 34));
    cWork.copy(cBase).lerp(cPeak, hT);
    colors[i * 3] = cWork.r;
    colors[i * 3 + 1] = cWork.g;
    colors[i * 3 + 2] = cWork.b;
  }
  terrainGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  terrainGeo.computeVertexNormals();

  const terrainMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.92,
    metalness: 0.02,
    flatShading: true,
  });
  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.receiveShadow = true;
  group.add(terrainMesh);
  disposables.push(terrainGeo, terrainMat);

  // 6. Instanced Biome Props (Trees, Cacti, Rocks)
  const treeProps = track.props.filter((p) => p.kind === 'tree' || p.kind === 'cactus');
  const rockProps = track.props.filter((p) => p.kind === 'rock' || p.kind === 'pillar');

  if (treeProps.length > 0) {
    const trunkGeo = new THREE.CylinderGeometry(0.28, 0.45, 2.4, 6);
    trunkGeo.translate(0, 1.2, 0);
    const trunkMat = new THREE.MeshStandardMaterial({
      color: track.biome === 'canyon' ? palette.foliageA : 0x78350f,
      roughness: 0.9,
      flatShading: true,
    });
    const crownGeo =
      track.biome === 'canyon'
        ? new THREE.CylinderGeometry(0.32, 0.36, 4.4, 6)
        : new THREE.ConeGeometry(2.1, 5.2, 6);
    crownGeo.translate(0, track.biome === 'canyon' ? 2.2 : 4.2, 0);
    const crownMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.82,
      flatShading: true,
    });

    const trunkInst = new THREE.InstancedMesh(trunkGeo, trunkMat, treeProps.length);
    const crownInst = new THREE.InstancedMesh(crownGeo, crownMat, treeProps.length);
    const dummy = new THREE.Object3D();
    const cA = new THREE.Color(palette.foliageA);
    const cB = new THREE.Color(palette.foliageB);
    const col = new THREE.Color();

    treeProps.forEach((p, idx) => {
      dummy.position.set(p.x, p.y - 0.3, p.z);
      dummy.rotation.set(0, p.rotY, 0);
      dummy.scale.setScalar(p.scale);
      dummy.updateMatrix();
      trunkInst.setMatrixAt(idx, dummy.matrix);
      crownInst.setMatrixAt(idx, dummy.matrix);
      col.copy(cA).lerp(cB, p.colorVariant);
      crownInst.setColorAt(idx, col);
    });
    trunkInst.instanceMatrix.needsUpdate = true;
    crownInst.instanceMatrix.needsUpdate = true;
    if (crownInst.instanceColor) crownInst.instanceColor.needsUpdate = true;
    trunkInst.computeBoundingSphere();
    crownInst.computeBoundingSphere();
    group.add(trunkInst, crownInst);
    disposables.push(trunkGeo, trunkMat, crownGeo, crownMat);
  }

  if (rockProps.length > 0) {
    const rockGeo = new THREE.DodecahedronGeometry(2.2, 0);
    rockGeo.translate(0, 1.1, 0);
    const rockMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.9,
      flatShading: true,
    });
    const rockInst = new THREE.InstancedMesh(rockGeo, rockMat, rockProps.length);
    const dummy = new THREE.Object3D();
    const baseRock = new THREE.Color(palette.rockColor);
    const col = new THREE.Color();

    rockProps.forEach((p, idx) => {
      dummy.position.set(p.x, p.y - 0.5, p.z);
      dummy.rotation.set(p.colorVariant * 0.4, p.rotY, p.colorVariant * 0.3);
      dummy.scale.set(p.scale * 1.2, p.scale * 0.9, p.scale);
      dummy.updateMatrix();
      rockInst.setMatrixAt(idx, dummy.matrix);
      col.copy(baseRock).multiplyScalar(0.85 + p.colorVariant * 0.35);
      rockInst.setColorAt(idx, col);
    });
    rockInst.instanceMatrix.needsUpdate = true;
    if (rockInst.instanceColor) rockInst.instanceColor.needsUpdate = true;
    rockInst.computeBoundingSphere();
    group.add(rockInst);
    disposables.push(rockGeo, rockMat);
  }

  return {
    group,
    palette,
    checkpointBeacons,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}
