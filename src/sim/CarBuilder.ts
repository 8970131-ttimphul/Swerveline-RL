import * as THREE from 'three';
import type { GarageConfig, SpoilerStyle } from './types';

export interface CarVisualRig {
  root: THREE.Group;
  bodyMesh: THREE.Mesh;
  accentMeshes: THREE.Mesh[];
  spoilerGroup: THREE.Group;
  tailLightMat: THREE.MeshStandardMaterial;
  frenzyGlowMat: THREE.MeshStandardMaterial;
  rimMat: THREE.MeshStandardMaterial;
  bodyMat: THREE.MeshPhysicalMaterial;
  accentMat: THREE.MeshStandardMaterial;
  wheels: {
    flPivot: THREE.Group;
    frPivot: THREE.Group;
    rlPivot: THREE.Group;
    rrPivot: THREE.Group;
    flSpin: THREE.Group;
    frSpin: THREE.Group;
    rlSpin: THREE.Group;
    rrSpin: THREE.Group;
  };
  shadowMesh: THREE.Mesh;
  dispose: () => void;
}

function createContactShadowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(64, 64, 12, 64, 64, 60);
  grad.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
  grad.addColorStop(0.6, 'rgba(0, 0, 0, 0.28)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildSpoiler(
  style: SpoilerStyle,
  bodyMat: THREE.Material,
  accentMat: THREE.Material
): THREE.Group {
  const group = new THREE.Group();
  if (style === 'none') return group;

  if (style === 'gt') {
    const pylonGeo = new THREE.BoxGeometry(0.08, 0.34, 0.22);
    const pylonL = new THREE.Mesh(pylonGeo, accentMat);
    pylonL.position.set(-0.55, 0.96, 1.62);
    pylonL.rotation.x = 0.2;
    const pylonR = new THREE.Mesh(pylonGeo, accentMat);
    pylonR.position.set(0.55, 0.96, 1.62);
    pylonR.rotation.x = 0.2;

    const wingGeo = new THREE.BoxGeometry(1.96, 0.08, 0.36);
    const wing = new THREE.Mesh(wingGeo, bodyMat);
    wing.position.set(0, 1.15, 1.72);
    wing.rotation.x = 0.12;

    const plateGeo = new THREE.BoxGeometry(0.05, 0.24, 0.4);
    const plateL = new THREE.Mesh(plateGeo, accentMat);
    plateL.position.set(-0.98, 1.14, 1.72);
    const plateR = new THREE.Mesh(plateGeo, accentMat);
    plateR.position.set(0.98, 1.14, 1.72);

    group.add(pylonL, pylonR, wing, plateL, plateR);
  } else if (style === 'ducktail') {
    const lipGeo = new THREE.BoxGeometry(1.86, 0.22, 0.28);
    const lip = new THREE.Mesh(lipGeo, bodyMat);
    lip.position.set(0, 0.9, 1.78);
    lip.rotation.x = -0.35;
    group.add(lip);
  } else if (style === 'rally') {
    const sideGeo = new THREE.BoxGeometry(0.1, 0.28, 0.42);
    const sideL = new THREE.Mesh(sideGeo, bodyMat);
    sideL.position.set(-0.82, 0.96, 1.68);
    const sideR = new THREE.Mesh(sideGeo, bodyMat);
    sideR.position.set(0.82, 0.96, 1.68);
    const topGeo = new THREE.BoxGeometry(1.74, 0.08, 0.36);
    const top = new THREE.Mesh(topGeo, accentMat);
    top.position.set(0, 1.08, 1.72);
    group.add(sideL, sideR, top);
  }
  return group;
}

/**
 * Builds a composite 10-part low-poly arcade rally coupe facing -Z, grounded at y = 0.
 */
export function buildPlayerCar(config: GarageConfig): CarVisualRig {
  const root = new THREE.Group();
  const disposables: { dispose: () => void }[] = [];

  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(config.bodyColor),
    roughness: 0.38,
    metalness: 0.14,
    clearcoat: 0.45,
    clearcoatRoughness: 0.2,
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(config.accentColor),
    roughness: 0.4,
    metalness: 0.25,
  });
  const chassisMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    roughness: 0.82,
    metalness: 0.2,
  });
  const glassMat = new THREE.MeshStandardMaterial({
    color: 0x0f172a,
    roughness: 0.08,
    metalness: 0.65,
  });
  const tireMat = new THREE.MeshStandardMaterial({
    color: 0x111827,
    roughness: 0.88,
    metalness: 0.05,
  });
  const rimMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(config.rimColor),
    roughness: 0.25,
    metalness: 0.85,
  });
  const headLightMat = new THREE.MeshStandardMaterial({
    color: 0xfef9c3,
    emissive: 0xfef08a,
    emissiveIntensity: 1.4,
    roughness: 0.2,
  });
  const tailLightMat = new THREE.MeshStandardMaterial({
    color: 0xff2244,
    emissive: 0xef4444,
    emissiveIntensity: 1.1,
    roughness: 0.25,
  });
  const frenzyGlowMat = new THREE.MeshStandardMaterial({
    color: 0x06b6d4,
    emissive: 0x06b6d4,
    emissiveIntensity: 0.0,
    roughness: 0.3,
  });
  const exhaustMat = new THREE.MeshStandardMaterial({
    color: 0x94a3b8,
    metalness: 0.92,
    roughness: 0.18,
  });

  disposables.push(
    bodyMat,
    accentMat,
    chassisMat,
    glassMat,
    tireMat,
    rimMat,
    headLightMat,
    tailLightMat,
    frenzyGlowMat,
    exhaustMat
  );

  // 1. Lower sculpted chassis & front splitter
  const chassisGeo = new THREE.BoxGeometry(1.94, 0.24, 3.85);
  const chassisMesh = new THREE.Mesh(chassisGeo, chassisMat);
  chassisMesh.position.set(0, 0.34, 0);
  chassisMesh.castShadow = true;
  root.add(chassisMesh);
  disposables.push(chassisGeo);

  // 2. Sculpted beveled coupe body profile (extruded side silhouette)
  const bodyShape = new THREE.Shape();
  // Profile in (z, y) where -z is front
  bodyShape.moveTo(-1.86, 0.36);
  bodyShape.lineTo(1.88, 0.36);
  bodyShape.lineTo(1.84, 0.88);
  bodyShape.lineTo(1.22, 0.96);
  bodyShape.lineTo(0.68, 1.34);
  bodyShape.lineTo(-0.36, 1.34);
  bodyShape.lineTo(-0.98, 0.9);
  bodyShape.lineTo(-1.78, 0.74);
  bodyShape.lineTo(-1.92, 0.48);
  bodyShape.closePath();

  const bodyGeo = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 1.76,
    bevelEnabled: true,
    bevelThickness: 0.12,
    bevelSize: 0.09,
    bevelSegments: 2,
  });
  bodyGeo.center();
  // Rotate so profile X maps to Z (length) and extrusion depth maps to X (width)
  bodyGeo.rotateY(Math.PI / 2);
  const bodyMesh = new THREE.Mesh(bodyGeo, bodyMat);
  bodyMesh.position.set(0, 0.84, 0);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);
  disposables.push(bodyGeo);

  // 3. Tinted greenhouse windshield & side windows
  const cabinGeo = new THREE.BoxGeometry(1.58, 0.42, 1.65);
  const cabinMesh = new THREE.Mesh(cabinGeo, glassMat);
  cabinMesh.position.set(0, 1.12, 0.18);
  root.add(cabinMesh);
  disposables.push(cabinGeo);

  // 4. Racing hood stripe / accent panels
  const stripeGeo = new THREE.BoxGeometry(0.42, 0.04, 2.25);
  const stripeMesh = new THREE.Mesh(stripeGeo, accentMat);
  stripeMesh.position.set(0, 0.91, -0.58);
  stripeMesh.rotation.x = 0.14;
  root.add(stripeMesh);
  disposables.push(stripeGeo);

  const sideSkirtGeo = new THREE.BoxGeometry(2.04, 0.1, 2.35);
  const sideSkirt = new THREE.Mesh(sideSkirtGeo, accentMat);
  sideSkirt.position.set(0, 0.34, 0);
  root.add(sideSkirt);
  disposables.push(sideSkirtGeo);

  // 5. Headlights & front grille
  const hlGeo = new THREE.BoxGeometry(0.38, 0.12, 0.08);
  const hlL = new THREE.Mesh(hlGeo, headLightMat);
  hlL.position.set(-0.64, 0.62, -1.94);
  const hlR = new THREE.Mesh(hlGeo, headLightMat);
  hlR.position.set(0.64, 0.62, -1.94);
  root.add(hlL, hlR);
  disposables.push(hlGeo);

  const grilleGeo = new THREE.BoxGeometry(0.86, 0.16, 0.08);
  const grille = new THREE.Mesh(grilleGeo, chassisMat);
  grille.position.set(0, 0.5, -1.95);
  root.add(grille);
  disposables.push(grilleGeo);

  // 6. Taillights & Frenzy Mode rear thruster strip
  const tlGeo = new THREE.BoxGeometry(0.46, 0.12, 0.08);
  const tlL = new THREE.Mesh(tlGeo, tailLightMat);
  tlL.position.set(-0.62, 0.72, 1.94);
  const tlR = new THREE.Mesh(tlGeo, tailLightMat);
  tlR.position.set(0.62, 0.72, 1.94);
  root.add(tlL, tlR);
  disposables.push(tlGeo);

  const frenzyBarGeo = new THREE.BoxGeometry(1.42, 0.1, 0.1);
  const frenzyBar = new THREE.Mesh(frenzyBarGeo, frenzyGlowMat);
  frenzyBar.position.set(0, 0.42, 1.93);
  root.add(frenzyBar);
  disposables.push(frenzyBarGeo);

  // 7. Twin exhaust pipes
  const pipeGeo = new THREE.CylinderGeometry(0.065, 0.075, 0.24, 10);
  pipeGeo.rotateX(Math.PI / 2);
  const pipeL = new THREE.Mesh(pipeGeo, exhaustMat);
  pipeL.position.set(-0.46, 0.3, 1.96);
  const pipeR = new THREE.Mesh(pipeGeo, exhaustMat);
  pipeR.position.set(0.46, 0.3, 1.96);
  root.add(pipeL, pipeR);
  disposables.push(pipeGeo);

  // 8. Selectable rear spoiler
  const spoilerGroup = buildSpoiler(config.spoiler, bodyMat, accentMat);
  root.add(spoilerGroup);

  // 9. Four wheel assemblies (rubber tire + metallic 5-spoke hub)
  const tireGeo = new THREE.CylinderGeometry(0.36, 0.36, 0.28, 16);
  tireGeo.rotateZ(Math.PI / 2);
  const rimGeo = new THREE.CylinderGeometry(0.22, 0.22, 0.3, 10);
  rimGeo.rotateZ(Math.PI / 2);
  const hubGeo = new THREE.BoxGeometry(0.32, 0.08, 0.34);
  disposables.push(tireGeo, rimGeo, hubGeo);

  const makeWheel = (x: number, z: number) => {
    const pivot = new THREE.Group();
    pivot.position.set(x, 0.36, z);
    const spin = new THREE.Group();
    const tire = new THREE.Mesh(tireGeo, tireMat);
    tire.castShadow = true;
    const rim = new THREE.Mesh(rimGeo, rimMat);
    const spoke1 = new THREE.Mesh(hubGeo, rimMat);
    const spoke2 = new THREE.Mesh(hubGeo, rimMat);
    spoke2.rotation.x = Math.PI / 2;
    spin.add(tire, rim, spoke1, spoke2);
    pivot.add(spin);
    root.add(pivot);
    return { pivot, spin };
  };

  const fl = makeWheel(-0.98, -1.24);
  const fr = makeWheel(0.98, -1.24);
  const rl = makeWheel(-1.0, 1.24);
  const rr = makeWheel(1.0, 1.24);

  // 10. Ground contact shadow disc
  const shadowTex = createContactShadowTexture();
  const shadowGeo = new THREE.PlaneGeometry(3.2, 5.2);
  shadowGeo.rotateX(-Math.PI / 2);
  const shadowMat = new THREE.MeshBasicMaterial({
    map: shadowTex,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
  });
  const shadowMesh = new THREE.Mesh(shadowGeo, shadowMat);
  shadowMesh.position.y = 0.025;
  root.add(shadowMesh);
  disposables.push(shadowTex, shadowGeo, shadowMat);

  return {
    root,
    bodyMesh,
    accentMeshes: [stripeMesh, sideSkirt],
    spoilerGroup,
    tailLightMat,
    frenzyGlowMat,
    rimMat,
    bodyMat,
    accentMat,
    wheels: {
      flPivot: fl.pivot,
      frPivot: fr.pivot,
      rlPivot: rl.pivot,
      rrPivot: rr.pivot,
      flSpin: fl.spin,
      frSpin: fr.spin,
      rlSpin: rl.spin,
      rrSpin: rr.spin,
    },
    shadowMesh,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

/**
 * Updates spoiler geometry and colors on an existing CarVisualRig when Garage changes.
 */
export function applyGarageToRig(rig: CarVisualRig, cfg: GarageConfig): void {
  rig.bodyMat.color.set(cfg.bodyColor);
  rig.accentMat.color.set(cfg.accentColor);
  rig.rimMat.color.set(cfg.rimColor);

  while (rig.spoilerGroup.children.length > 0) {
    const child = rig.spoilerGroup.children[0] as THREE.Mesh;
    rig.spoilerGroup.remove(child);
    child.geometry?.dispose();
  }
  const fresh = buildSpoiler(cfg.spoiler, rig.bodyMat, rig.accentMat);
  while (fresh.children.length > 0) {
    rig.spoilerGroup.add(fresh.children[0]);
  }
}

function createGhostLabelTexture(
  label: string,
  accentHex: string
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, 256, 64);

  // Dark pill background
  const r = 16;
  ctx.fillStyle = 'rgba(2, 6, 23, 0.84)';
  ctx.beginPath();
  ctx.moveTo(r + 8, 8);
  ctx.lineTo(248 - r, 8);
  ctx.quadraticCurveTo(248, 8, 248, 8 + r);
  ctx.lineTo(248, 56 - r);
  ctx.quadraticCurveTo(248, 56, 248 - r, 56);
  ctx.lineTo(r + 8, 56);
  ctx.quadraticCurveTo(8, 56, 8, 56 - r);
  ctx.lineTo(8, 8 + r);
  ctx.quadraticCurveTo(8, 8, r + 8, 8);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 3;
  ctx.stroke();

  // Colored driver dot
  ctx.fillStyle = accentHex;
  ctx.beginPath();
  ctx.arc(30, 32, 8, 0, Math.PI * 2);
  ctx.fill();

  // Driver label
  ctx.fillStyle = '#F8FAFC';
  ctx.font = 'bold 24px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  const text = label.trim().slice(0, 14) || 'Ghost';
  ctx.fillText(text, 48, 33, 188);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds a translucent non-colliding ghost vehicle silhouette with an optional floating nametag.
 */
export function buildGhostCar(
  color = '#06B6D4',
  label?: string
): {
  group: THREE.Group;
  setColor: (hex: string) => void;
  setLabel: (nextLabel?: string) => void;
  dispose: () => void;
} {
  const group = new THREE.Group();
  let currentColor = color;
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(color),
    emissive: new THREE.Color(color),
    emissiveIntensity: 0.38,
    transparent: true,
    opacity: 0.44,
    depthWrite: false,
    roughness: 0.25,
  });

  const bodyGeo = new THREE.BoxGeometry(1.88, 0.62, 3.8);
  const body = new THREE.Mesh(bodyGeo, mat);
  body.position.y = 0.64;

  const cabinGeo = new THREE.BoxGeometry(1.52, 0.44, 1.65);
  const cabin = new THREE.Mesh(cabinGeo, mat);
  cabin.position.set(0, 1.12, 0.18);

  const wheelGeo = new THREE.CylinderGeometry(0.35, 0.35, 0.26, 12);
  wheelGeo.rotateZ(Math.PI / 2);
  const wheelOffsets = [
    [-0.96, 0.35, -1.24],
    [0.96, 0.35, -1.24],
    [-0.96, 0.35, 1.24],
    [0.96, 0.35, 1.24],
  ];
  for (const [wx, wy, wz] of wheelOffsets) {
    const w = new THREE.Mesh(wheelGeo, mat);
    w.position.set(wx, wy, wz);
    group.add(w);
  }
  group.add(body, cabin);

  let labelTex: THREE.CanvasTexture | null = null;
  let labelMat: THREE.SpriteMaterial | null = null;
  let labelSprite: THREE.Sprite | null = null;

  const applyLabel = (nextLabel?: string) => {
    if (labelSprite) {
      group.remove(labelSprite);
      labelSprite = null;
    }
    if (labelMat) {
      labelMat.dispose();
      labelMat = null;
    }
    if (labelTex) {
      labelTex.dispose();
      labelTex = null;
    }
    const cleaned = nextLabel?.trim();
    if (!cleaned) return;
    labelTex = createGhostLabelTexture(cleaned, currentColor);
    labelMat = new THREE.SpriteMaterial({
      map: labelTex,
      transparent: true,
      depthWrite: false,
    });
    labelSprite = new THREE.Sprite(labelMat);
    labelSprite.position.set(0, 2.25, 0);
    labelSprite.scale.set(3.4, 0.85, 1);
    group.add(labelSprite);
  };

  if (label) {
    applyLabel(label);
  }

  return {
    group,
    setColor: (hex: string) => {
      currentColor = hex;
      mat.color.set(hex);
      mat.emissive.set(hex);
    },
    setLabel: applyLabel,
    dispose: () => {
      applyLabel(undefined);
      bodyGeo.dispose();
      cabinGeo.dispose();
      wheelGeo.dispose();
      mat.dispose();
    },
  };
}
