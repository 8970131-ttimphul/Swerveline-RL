import * as THREE from 'three';
import type { BarrierObject } from './types';

export interface BuiltBarriersScene {
  group: THREE.Group;
  meshes: THREE.Mesh[];
  sync: (barriers: readonly BarrierObject[]) => void;
  dispose: () => void;
}

function makeBarrierTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;

  // Metallic rail base
  ctx.fillStyle = '#e2e8f0';
  ctx.fillRect(0, 0, 256, 64);

  // Darker steel recessed channel + bottom shadow band
  ctx.fillStyle = '#94a3b8';
  ctx.fillRect(0, 24, 256, 16);
  ctx.fillStyle = '#475569';
  ctx.fillRect(0, 50, 256, 14);

  // Red & white hazard stripe caps at both ends of each barrier object
  for (let x = 0; x < 48; x += 16) {
    ctx.fillStyle = (x / 16) % 2 === 0 ? '#ef4444' : '#f8fafc';
    ctx.fillRect(x, 0, 16, 22);
    ctx.fillRect(256 - x - 16, 0, 16, 22);
  }

  // Reflective amber center markers
  ctx.fillStyle = '#f59e0b';
  ctx.fillRect(118, 6, 20, 10);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = Math.min(4, maxAnisotropy);
  return tex;
}

/**
 * Builds barriers as their own independent Three.js scene object group, where each
 * barrier segment is its own discrete THREE.Mesh with individual transform state.
 */
export function buildBarriersScene(
  barriers: readonly BarrierObject[],
  maxAnisotropy: number = 1
): BuiltBarriersScene {
  const group = new THREE.Group();
  group.name = 'barriers';

  const meshes: THREE.Mesh[] = [];
  if (barriers.length === 0) {
    return {
      group,
      meshes,
      sync: () => {},
      dispose: () => {},
    };
  }

  const ref = barriers[0];
  const geo = new THREE.BoxGeometry(
    ref.halfWidth * 2,
    ref.halfHeight * 2,
    ref.halfLength * 2
  );
  // Anchor mesh origin at base of barrier (y = 0) so b.y sits flush on the roadbed
  geo.translate(0, ref.halfHeight, 0);

  const tex = makeBarrierTexture(maxAnisotropy);
  const mat = new THREE.MeshStandardMaterial({
    map: tex,
    roughness: 0.42,
    metalness: 0.45,
  });

  for (let i = 0; i < barriers.length; i++) {
    const b = barriers[i];
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = b.id;
    mesh.position.set(b.x, b.y, b.z);
    mesh.rotation.order = 'YXZ';
    mesh.rotation.set(b.pitch, b.yaw, b.roll);
    group.add(mesh);
    meshes.push(mesh);
  }

  const sync = (liveBarriers: readonly BarrierObject[]) => {
    const count = Math.min(meshes.length, liveBarriers.length);
    for (let i = 0; i < count; i++) {
      const b = liveBarriers[i];
      const mesh = meshes[i];
      mesh.position.set(b.x, b.y, b.z);
      mesh.rotation.set(b.pitch, b.yaw, b.roll);
    }
  };

  const dispose = () => {
    geo.dispose();
    mat.dispose();
    tex.dispose();
  };

  return { group, meshes, sync, dispose };
}
