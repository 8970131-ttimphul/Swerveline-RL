import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Camera, Ghost, Play, RotateCcw, Sparkles } from 'lucide-react';
import { buildBarriersScene, type BuiltBarriersScene } from '../sim/BarrierMeshBuilder';
import { buildGhostCar, buildPlayerCar, type CarVisualRig } from '../sim/CarBuilder';
import { buildTrackScene, type BuiltTrackScene } from '../sim/TrackMeshBuilder';
import { cloneBarriers } from '../sim/barriers';
import {
  createInitialVehicleState,
  PHYSICS_CONSTANTS,
  stepVehiclePhysics,
} from '../sim/physics';
import {
  createRaceSession,
  decodeControlInput,
  encodeControlInput,
  recoverToCheckpoint,
  sampleGhostAtTime,
  updateRaceSession,
} from '../sim/raceSession';
import { sampleTrackAt } from '../sim/trackGen';
import type { BarrierObject, ControlInput, GhostRecording, TrackData, VehicleState } from '../sim/types';
import {
  createSteerSmoother,
  evaluateStepPolicy,
  resetSteerSmoother,
  type PolicyMode,
  type RLModelId,
} from '../rl/policy';
import { OBS_DIM, type SensorSnapshot } from '../rl/observations';
import { buildRecordedKeyRun, KEY_BITS, type RecordedKeyRun } from '../rl/keyRecorder';
import { formatTimeMs } from '../rl/benchmarks';
import { TrackMinimap } from './TrackMinimap';

export type ViewportMode = 'watch-ai' | 'manual' | 'replay-run';
export type ViewportCamera = 'chase' | 'overhead' | 'cockpit';

interface TrackViewportProps {
  track: TrackData;
  weights: Float32Array;
  policyMode: PolicyMode;
  modelId: RLModelId;
  previewKey?: string | null;
  viewportMode: ViewportMode;
  replayRun: RecordedKeyRun | null;
  humanGhost?: GhostRecording | null;
  bestTrajectory?: Array<{ x: number; y: number; z: number; yaw: number; frenzyMode: boolean }>;
  onChangeViewportMode: (mode: ViewportMode) => void;
  onManualFinish?: (run: RecordedKeyRun) => void;
}

interface LiveHudState {
  elapsedMs: number;
  speed: number;
  gear: number;
  surface: string;
  onTrack: boolean;
  frenzyMode: boolean;
  checkpointIdx: number;
  totalCheckpoints: number;
  progress: number;
  keyMask: number;
  carX: number;
  carZ: number;
  carYaw: number;
  sensors: SensorSnapshot | null;
  finishedMs: number | null;
  ghostPose: { x: number; z: number; yaw: number; color?: string } | null;
}

function detectSoftwareWebGL(): boolean {
  try {
    const c = document.createElement('canvas');
    const gl =
      c.getContext('webgl2') ||
      c.getContext('webgl') ||
      c.getContext('experimental-webgl');
    if (!gl) return true;
    const ext = (gl as WebGLRenderingContext).getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    const rendererStr = String(
      (gl as WebGLRenderingContext).getParameter(ext.UNMASKED_RENDERER_WEBGL) || ''
    );
    return /swiftshader|llvmpipe|software|mesa offscreen/i.test(rendererStr);
  } catch {
    return false;
  }
}

export function TrackViewport({
  track,
  weights,
  policyMode,
  modelId,
  previewKey = null,
  viewportMode,
  replayRun,
  humanGhost = null,
  bestTrajectory,
  onChangeViewportMode,
  onManualFinish,
}: TrackViewportProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [cameraMode, setCameraMode] = useState<ViewportCamera>('chase');
  const [showGhost, setShowGhost] = useState<boolean>(true);
  const [resetNonce, setResetNonce] = useState(0);
  const [hud, setHud] = useState<LiveHudState>({
    elapsedMs: 0,
    speed: 0,
    gear: 1,
    surface: 'asphalt',
    onTrack: true,
    frenzyMode: false,
    checkpointIdx: 0,
    totalCheckpoints: track.checkpoints.length,
    progress: 0,
    keyMask: 0,
    carX: track.startGate.x,
    carZ: track.startGate.z,
    carYaw: track.startGate.yaw,
    sensors: null,
    finishedMs: null,
    ghostPose: null,
  });

  // Mutable refs so Three.js scene mounts once and never tears down on HUD updates
  const trackRef = useRef(track);
  const weightsRef = useRef(weights);
  const policyModeRef = useRef(policyMode);
  const modelIdRef = useRef(modelId);
  const viewportModeRef = useRef(viewportMode);
  const replayRunRef = useRef(replayRun);
  const humanGhostRef = useRef<GhostRecording | null>(humanGhost);
  const showGhostRef = useRef<boolean>(showGhost);
  const cameraModeRef = useRef(cameraMode);
  const onManualFinishRef = useRef(onManualFinish);

  trackRef.current = track;
  weightsRef.current = weights;
  policyModeRef.current = policyMode;
  modelIdRef.current = modelId;
  viewportModeRef.current = viewportMode;
  replayRunRef.current = replayRun;
  humanGhostRef.current = humanGhost;
  showGhostRef.current = showGhost;
  cameraModeRef.current = cameraMode;
  onManualFinishRef.current = onManualFinish;

  const simRef = useRef<{
    rebuildTrack?: (t: TrackData) => void;
    resetSimulation?: () => void;
    updateTrajectory?: (pts?: Array<{ x: number; y: number; z: number }>) => void;
    syncGhost?: (ghost: GhostRecording | null, visible: boolean) => void;
  }>({});

  // Rebuild 3D track when track seed changes
  useEffect(() => {
    simRef.current.rebuildTrack?.(track);
  }, [track]);

  // Reset car when mode, preview attempt, or reset button triggers
  useEffect(() => {
    simRef.current.resetSimulation?.();
  }, [viewportMode, replayRun?.id, previewKey, resetNonce]);

  // Update 3D racing line preview when bestTrajectory changes
  useEffect(() => {
    simRef.current.updateTrajectory?.(bestTrajectory);
  }, [bestTrajectory]);

  // Sync 3D Human WR Ghost car without resetting the AI car or WebGL scene
  useEffect(() => {
    simRef.current.syncGhost?.(humanGhost, showGhost);
  }, [humanGhost, showGhost]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareWebGL();
    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth || 800, container.clientHeight || 500);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.setAttribute('data-testid', 'rl-race-canvas');
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(
      62,
      (container.clientWidth || 800) / (container.clientHeight || 500),
      0.2,
      1100
    );

    const hemi = new THREE.HemisphereLight(0xcbe8ff, 0x6b5344, 0.8);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xfff4d6, 1.35);
    sun.position.set(45, 85, 35);
    sun.castShadow = !isSoftwareGl;
    sun.shadow.mapSize.set(1024, 1024);
    const sunTarget = new THREE.Object3D();
    scene.add(sunTarget);
    sun.target = sunTarget;
    scene.add(sun);

    const carRig: CarVisualRig = buildPlayerCar({
      bodyColor: '#F59E0B',
      accentColor: '#0F172A',
      rimColor: '#E2E8F0',
      spoiler: 'gt',
    });
    scene.add(carRig.root);

    let builtTrack: BuiltTrackScene | null = null;
    let builtBarriers: BuiltBarriersScene | null = null;
    let barriers: BarrierObject[] = [];
    let trajLine: THREE.Line | null = null;
    let ghostRig: ReturnType<typeof buildGhostCar> | null = null;
    let ghostKey = '';

    const handleContextLost = (e: Event) => {
      e.preventDefault();
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost);

    let vehicle: VehicleState = createInitialVehicleState(trackRef.current);
    let session = createRaceSession(trackRef.current);
    let replayTick = 0;
    let manualKeysMaskList: number[] = [];
    let manualCheckpointsMs: number[] = [];
    let finishPauseTimer = 0;
    let finishedMs: number | null = null;
    let latestSensors: SensorSnapshot | null = null;
    let latestKeyMask = 0;

    const obsBuf = new Float32Array(OBS_DIM);
    const steerSmoother = createSteerSmoother();
    const keysHeld = new Set<string>();
    const camPos = new THREE.Vector3();
    const camLook = new THREE.Vector3();
    const _v1 = new THREE.Vector3();
    const _v2 = new THREE.Vector3();
    let camInit = false;
    let camRevBlend = 0;
    let watchTippedTicks = 0;

    const rebuildTrack = (nextTrack: TrackData) => {
      if (builtTrack) {
        scene.remove(builtTrack.group);
        builtTrack.dispose();
      }
      if (builtBarriers) {
        scene.remove(builtBarriers.group);
        builtBarriers.dispose();
      }
      const maxAniso = renderer.capabilities.getMaxAnisotropy();
      builtTrack = buildTrackScene(nextTrack, maxAniso);
      scene.add(builtTrack.group);
      barriers = cloneBarriers(nextTrack.barriers);
      builtBarriers = buildBarriersScene(barriers, maxAniso);
      scene.add(builtBarriers.group);
      scene.background = new THREE.Color(builtTrack.palette.skyColor);
      scene.fog = new THREE.FogExp2(builtTrack.palette.fogColor, 0.0026);
      resetSimulation();
    };

    const resetSimulation = () => {
      const t = trackRef.current;
      barriers = cloneBarriers(t.barriers);
      builtBarriers?.sync(barriers);
      vehicle = createInitialVehicleState(t);
      session = createRaceSession(t);
      replayTick = 0;
      manualKeysMaskList = [];
      manualCheckpointsMs = [];
      finishPauseTimer = 0;
      finishedMs = null;
      camInit = false;
      camRevBlend = 0;
      watchTippedTicks = 0;
      resetSteerSmoother(steerSmoother);
      if (builtTrack) {
        for (const mat of builtTrack.checkpointBeacons) {
          mat.color.setHex(0xf59e0b);
          mat.emissive.setHex(0xf59e0b);
        }
      }
    };

    const updateTrajectory = (pts?: Array<{ x: number; y: number; z: number }>) => {
      if (trajLine) {
        scene.remove(trajLine);
        trajLine.geometry.dispose();
        (trajLine.material as THREE.Material).dispose();
        trajLine = null;
      }
      if (!pts || pts.length < 2) return;
      const vecs = pts.map((p) => new THREE.Vector3(p.x, p.y + 0.35, p.z));
      const geo = new THREE.BufferGeometry().setFromPoints(vecs);
      const mat = new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.85 });
      trajLine = new THREE.Line(geo, mat);
      scene.add(trajLine);
    };

    const syncGhost = (ghost: GhostRecording | null, visible: boolean) => {
      if (!ghost || ghost.frames.length === 0) {
        if (ghostRig) {
          ghostRig.group.visible = false;
        }
        return;
      }
      const nextKey = `${ghost.id}::${ghost.label ?? ''}::${ghost.carColor ?? ''}::${ghost.timeMs ?? 0}`;
      if (!ghostRig || nextKey !== ghostKey) {
        if (ghostRig) {
          scene.remove(ghostRig.group);
          ghostRig.dispose();
        }
        const label = ghost.label
          ? `${ghost.label.slice(0, 10)} ${((ghost.timeMs ?? 0) / 1000).toFixed(2)}s`
          : 'Human WR';
        ghostRig = buildGhostCar(ghost.carColor || '#10B981', label);
        scene.add(ghostRig.group);
        ghostKey = nextKey;
      }
      ghostRig.group.visible = visible;
    };

    simRef.current.rebuildTrack = rebuildTrack;
    simRef.current.resetSimulation = resetSimulation;
    simRef.current.updateTrajectory = updateTrajectory;
    simRef.current.syncGhost = syncGhost;

    rebuildTrack(trackRef.current);
    updateTrajectory(bestTrajectory);
    syncGhost(humanGhostRef.current, showGhostRef.current);

    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      keysHeld.add(e.code);
      if (viewportModeRef.current === 'manual') {
        if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) {
          e.preventDefault();
        }
        if (e.code === 'KeyF') resetSimulation();
        if (e.code === 'KeyR') {
          vehicle = recoverToCheckpoint(session, trackRef.current);
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      keysHeld.delete(e.code);
    };

    const onBlur = () => keysHeld.clear();

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth || 800;
      const h = container.clientHeight || 500;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    let lastTime = performance.now();
    let accum = 0;
    let hudTimer = 0;
    let disposed = false;

    const getManualInput = (): ControlInput => ({
      throttle: keysHeld.has('KeyW') || keysHeld.has('ArrowUp'),
      reverse: keysHeld.has('KeyS') || keysHeld.has('ArrowDown'),
      left: keysHeld.has('KeyA') || keysHeld.has('ArrowLeft'),
      right: keysHeld.has('KeyD') || keysHeld.has('ArrowRight'),
      handbrake: keysHeld.has('Space'),
    });

    const syncCarMesh = () => {
      carRig.root.position.set(vehicle.x, vehicle.y + vehicle.suspensionHeave, vehicle.z);
      carRig.root.rotation.order = 'YXZ';
      carRig.root.rotation.set(vehicle.pitch, vehicle.yaw, vehicle.roll);
      carRig.wheels.flPivot.rotation.y = vehicle.steerAngle;
      carRig.wheels.frPivot.rotation.y = vehicle.steerAngle;
      carRig.wheels.flSpin.rotation.x = -vehicle.wheelSpin;
      carRig.wheels.frSpin.rotation.x = -vehicle.wheelSpin;
      carRig.wheels.rlSpin.rotation.x = -vehicle.wheelSpin;
      carRig.wheels.rrSpin.rotation.x = -vehicle.wheelSpin;
      carRig.frenzyGlowMat.emissiveIntensity = vehicle.frenzyMode ? 2.2 : 0.1;
      carRig.tailLightMat.emissiveIntensity = (latestKeyMask & KEY_BITS.S) ? 2.0 : 0.45;
    };

    const updateCamera = (dt: number) => {
      const mode = cameraModeRef.current;
      const targetRev =
        vehicle.backwardSpeed > 20 ? 1 : vehicle.forwardSpeed > 6 ? 0 : camRevBlend;
      camRevBlend += (targetRev - camRevBlend) * (1 - Math.exp(-4.2 * dt));

      if (mode === 'overhead') {
        _v1.set(vehicle.x + 12, vehicle.y + 42, vehicle.z + 24);
        _v2.set(vehicle.x, vehicle.y, vehicle.z - 12);
      } else if (mode === 'cockpit') {
        const dirSign = camRevBlend > 0.55 ? -1 : 1;
        const fx = -Math.sin(vehicle.yaw) * dirSign;
        const fz = -Math.cos(vehicle.yaw) * dirSign;
        _v1.set(vehicle.x + fx * 0.25, vehicle.y + 1.48, vehicle.z + fz * 0.25);
        _v2.set(vehicle.x + fx * 28, vehicle.y + 1.2, vehicle.z + fz * 28);
      } else {
        const orbitAngle = vehicle.yaw + Math.PI * camRevBlend;
        const cx = Math.sin(orbitAngle);
        const cz = Math.cos(orbitAngle);
        const pull = Math.min(5.0, vehicle.totalSpeed * 0.025);
        _v1.set(vehicle.x + cx * (11.2 + pull), vehicle.y + 4.8 + pull * 0.28, vehicle.z + cz * (11.2 + pull));
        _v2.set(vehicle.x - cx * 8, vehicle.y + 1.7, vehicle.z - cz * 8);
      }

      if (!camInit) {
        camPos.copy(_v1);
        camLook.copy(_v2);
        camInit = true;
      } else {
        camPos.lerp(_v1, 1 - Math.exp(-10 * dt));
        camLook.lerp(_v2, 1 - Math.exp(-14 * dt));
      }
      camera.position.copy(camPos);
      camera.lookAt(camLook);

      sun.position.set(vehicle.x + 42, vehicle.y + 78, vehicle.z + 32);
      sunTarget.position.set(vehicle.x, vehicle.y, vehicle.z);
    };

    const tick = (now: number) => {
      if (disposed) return;
      const rawDt = Math.max(0, (now - lastTime) / 1000);
      lastTime = now;
      const dt = Math.min(rawDt, isSoftwareGl ? 0.08 : 0.05);

      const t = trackRef.current;
      const vMode = viewportModeRef.current;

      if (finishedMs !== null) {
        finishPauseTimer += dt;
        if (vMode !== 'manual' && finishPauseTimer > 1.3) {
          resetSimulation();
        }
      } else {
        accum += dt;
        let steps = 0;
        const maxSteps = isSoftwareGl ? 4 : 6;
        while (accum >= PHYSICS_CONSTANTS.FIXED_DT && steps < maxSteps) {
          let input: ControlInput;
          if (vMode === 'manual') {
            input = getManualInput();
            latestSensors = null;
          } else if (vMode === 'replay-run' && replayRunRef.current) {
            const masks = replayRunRef.current.tickMasks;
            const m = replayTick < masks.length ? masks[replayTick] : 0;
            input = decodeControlInput(m);
            replayTick++;
            latestSensors = null;
          } else {
            const evalRes = evaluateStepPolicy(
              weightsRef.current,
              vehicle,
              t,
              obsBuf,
              policyModeRef.current,
              session.nextCheckpointIndex,
              modelIdRef.current,
              steerSmoother
            );
            input = evalRes.input;
            latestSensors = evalRes.sensors;
          }

          latestKeyMask = encodeControlInput(input);
          if (vMode === 'manual') {
            manualKeysMaskList.push(latestKeyMask);
          }

          const prev = vehicle;
          vehicle = stepVehiclePhysics(
            prev,
            input,
            t,
            PHYSICS_CONSTANTS.FIXED_DT,
            undefined,
            barriers
          );

          // Auto-recover if AI falls off world during watch loop
          if (vehicle.y < t.bounds.minY - 30) {
            if (vMode === 'watch-ai') {
              resetSimulation();
              break;
            } else {
              vehicle = recoverToCheckpoint(session, t);
            }
          }

          const res = updateRaceSession(
            session,
            t,
            prev,
            vehicle,
            PHYSICS_CONSTANTS.FIXED_DT,
            input
          );
          if (res.checkpointPassed !== null) {
            if (vMode === 'manual') {
              manualCheckpointsMs.push(Math.round(session.elapsedMs));
            }
            const mat = builtTrack?.checkpointBeacons[res.checkpointPassed];
            if (mat) {
              mat.color.setHex(0x10b981);
              mat.emissive.setHex(0x10b981);
            }
          }
          if (res.finished) {
            finishedMs = Math.round(session.elapsedMs);
            if (vMode === 'manual' && onManualFinishRef.current) {
              const recorded = buildRecordedKeyRun({
                track: t,
                policyMode: 'human',
                generation: 0,
                timeMs: session.elapsedMs,
                checkpointsMs: manualCheckpointsMs,
                maxSpeed: session.maxSpeed,
                maxBackwardSpeed: session.maxBackwardSpeed,
                usedFrenzy: session.usedFrenzy,
                tickMasks: manualKeysMaskList,
              });
              onManualFinishRef.current(recorded);
            }
            break;
          }

          if (vMode === 'watch-ai') {
            if (vehicle.tippedOver) {
              watchTippedTicks++;
              if (watchTippedTicks > 30) {
                resetSimulation();
                break;
              }
            } else {
              watchTippedTicks = 0;
            }
          }

          // Restart watch-ai if stuck > 45s or finished replay run
          if (vMode === 'watch-ai' && session.elapsedMs > 45000) {
            resetSimulation();
            break;
          }
          if (vMode === 'replay-run' && replayRunRef.current && replayTick >= replayRunRef.current.tickMasks.length + 30) {
            resetSimulation();
            break;
          }

          accum -= PHYSICS_CONSTANTS.FIXED_DT;
          steps++;
        }
        builtBarriers?.sync(barriers);
      }

      let latestGhostPose: { x: number; z: number; yaw: number; color?: string } | null = null;
      if (ghostRig && humanGhostRef.current && showGhostRef.current) {
        const elapsedSec = (finishedMs ?? session.elapsedMs) / 1000;
        const gf = sampleGhostAtTime(humanGhostRef.current, elapsedSec);
        if (gf) {
          ghostRig.group.visible = true;
          ghostRig.group.position.set(gf.x, gf.y, gf.z);
          ghostRig.group.rotation.order = 'YXZ';
          ghostRig.group.rotation.set(gf.pitch, gf.yaw, gf.roll);
          latestGhostPose = {
            x: gf.x,
            z: gf.z,
            yaw: gf.yaw,
            color: humanGhostRef.current.carColor || '#10B981',
          };
        } else {
          ghostRig.group.visible = false;
        }
      } else if (ghostRig) {
        ghostRig.group.visible = false;
      }

      syncCarMesh();
      updateCamera(dt);
      renderer.render(scene, camera);

      hudTimer += dt;
      if (hudTimer >= 0.08) {
        hudTimer = 0;
        setHud({
          elapsedMs: finishedMs ?? session.elapsedMs,
          speed: Math.round(vehicle.totalSpeed),
          gear: vehicle.gear,
          surface: vehicle.surface,
          onTrack: vehicle.onTrack,
          frenzyMode: vehicle.frenzyMode,
          checkpointIdx: session.nextCheckpointIndex,
          totalCheckpoints: session.totalCheckpoints,
          progress: vehicle.progress,
          keyMask: latestKeyMask,
          carX: vehicle.x,
          carZ: vehicle.z,
          carYaw: vehicle.yaw,
          sensors: latestSensors,
          finishedMs,
          ghostPose: latestGhostPose,
        });
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      if (builtTrack) builtTrack.dispose();
      if (builtBarriers) builtBarriers.dispose();
      if (ghostRig) ghostRig.dispose();
      carRig.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  const cycleCamera = () => {
    setCameraMode((prev) =>
      prev === 'chase' ? 'overhead' : prev === 'overhead' ? 'cockpit' : 'chase'
    );
  };

  const keys = [
    { bit: KEY_BITS.W, label: 'W', title: 'Throttle' },
    { bit: KEY_BITS.A, label: 'A', title: 'Steer Left' },
    { bit: KEY_BITS.S, label: 'S', title: 'Brake / Reverse' },
    { bit: KEY_BITS.D, label: 'D', title: 'Steer Right' },
    { bit: KEY_BITS.SPACE, label: 'SPC', title: 'Handbrake' },
  ];

  return (
    <div className="relative w-full h-[360px] sm:h-[480px] lg:h-[600px] rounded-xl overflow-hidden border border-slate-800 bg-slate-950">
      <div ref={mountRef} className="w-full h-full" />

      {/* Top HUD Row: Timer Left, Controls Right (wraps cleanly on narrow mobile) */}
      <div className="absolute top-2.5 left-2.5 right-2.5 sm:top-3 sm:left-3 sm:right-3 pointer-events-none flex flex-wrap items-start justify-between gap-2">
        {/* Timer & Track Info */}
        <div className="flex flex-col gap-1.5">
          <div className="px-2.5 py-1.5 sm:px-3.5 sm:py-2 rounded-lg bg-slate-950/90 border border-slate-700/75 shadow-lg">
            <div className="flex items-baseline gap-2.5">
              <span
                className="font-mono-tabular text-lg sm:text-2xl font-bold text-slate-50 tracking-tight"
                data-testid="viewport-timer"
              >
                {formatTimeMs(hud.elapsedMs)}
              </span>
              <span className="font-mono-tabular text-[11px] sm:text-xs font-bold text-amber-400">
                CP {hud.checkpointIdx}/{hud.totalCheckpoints}
              </span>
            </div>
            <div className="mt-0.5 flex items-center gap-1.5 text-[11px] sm:text-xs text-slate-300">
              <span className="font-mono-tabular">{track.seed}</span>
              <span aria-hidden="true">·</span>
              <span className="capitalize">{track.biome}</span>
              <span aria-hidden="true" className="hidden sm:inline">·</span>
              <span className="capitalize hidden sm:inline">{hud.surface}</span>
            </div>
            {humanGhost && (
              <div
                className="mt-0.5 flex items-center gap-1.5 text-[11px] text-emerald-300"
                data-testid="viewport-ghost-status"
              >
                <span>WR Ghost · {humanGhost.label}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono-tabular">{formatTimeMs(humanGhost.timeMs)}</span>
              </div>
            )}
          </div>

          {hud.finishedMs !== null && (
            <div className="px-2.5 py-1 rounded-lg bg-emerald-950/95 border border-emerald-500/60 text-xs font-semibold text-emerald-300">
              Finished in {formatTimeMs(hud.finishedMs)}
            </div>
          )}
        </div>

        {/* Viewport Mode & Camera Controls */}
        <div className="pointer-events-auto flex items-center gap-1.5 sm:gap-2">
          <div className="flex items-center p-0.5 sm:p-1 rounded-lg bg-slate-950/90 border border-slate-700/75">
            <button
              type="button"
              onClick={() => onChangeViewportMode('watch-ai')}
              className={`px-2 py-1 sm:px-2.5 text-[11px] sm:text-xs font-semibold rounded whitespace-nowrap shrink-0 ${
                viewportMode === 'watch-ai'
                  ? 'bg-amber-500 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              Watch AI
            </button>
            <button
              type="button"
              onClick={() => onChangeViewportMode('manual')}
              className={`px-2 py-1 sm:px-2.5 text-[11px] sm:text-xs font-semibold rounded whitespace-nowrap shrink-0 ${
                viewportMode === 'manual'
                  ? 'bg-amber-500 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              Manual
            </button>
            {replayRun && (
              <button
                type="button"
                onClick={() => onChangeViewportMode('replay-run')}
                className={`px-2 py-1 sm:px-2.5 text-[11px] sm:text-xs font-semibold rounded whitespace-nowrap shrink-0 ${
                  viewportMode === 'replay-run'
                    ? 'bg-cyan-500 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                Replay
              </button>
            )}
          </div>

          {humanGhost && (
            <button
              type="button"
              data-testid="ghost-toggle-btn"
              aria-label="Toggle Human WR Ghost"
              aria-pressed={showGhost}
              onClick={() => setShowGhost((g) => !g)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium whitespace-nowrap shrink-0 ${
                showGhost
                  ? 'bg-emerald-950/90 border-emerald-500/60 text-emerald-300'
                  : 'bg-slate-950/90 border-slate-700/75 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Ghost className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">WR Ghost</span>
            </button>
          )}

          <button
            type="button"
            onClick={cycleCamera}
            aria-label="Cycle camera angle"
            className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-950/90 border border-slate-700/75 text-xs font-medium text-slate-200 hover:bg-slate-900 whitespace-nowrap shrink-0"
          >
            <Camera className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
            <span className="capitalize">{cameraMode}</span>
          </button>

          <button
            type="button"
            onClick={() => setResetNonce((n) => n + 1)}
            aria-label="Restart viewport run"
            className="p-1.5 rounded-lg bg-slate-950/90 border border-slate-700/75 text-slate-200 hover:bg-slate-900"
          >
            <RotateCcw className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Bottom-left Live Key Input Matrix & Speedometer */}
      <div className="absolute bottom-2.5 left-2.5 sm:bottom-3 sm:left-3 pointer-events-none flex flex-col gap-2">
        <div className="flex items-center gap-2.5 sm:gap-3 px-2.5 py-1.5 sm:px-3 sm:py-2 rounded-lg bg-slate-950/90 border border-slate-700/75">
          <div className="flex items-center gap-1 sm:gap-1.5">
            {keys.map((k) => {
              const active = (hud.keyMask & k.bit) !== 0;
              return (
                <div
                  key={k.label}
                  className={`min-w-[26px] sm:min-w-[30px] h-6 sm:h-7 px-1 sm:px-1.5 rounded flex items-center justify-center font-mono-tabular text-[10px] sm:text-[11px] font-bold border ${
                    active
                      ? 'bg-amber-500 border-amber-300 text-slate-950'
                      : 'bg-slate-900 border-slate-700 text-slate-500'
                  }`}
                >
                  {k.label}
                </div>
              );
            })}
          </div>
          <div className="h-5 sm:h-6 w-px bg-slate-800" />
          <div className="flex items-baseline gap-1.5 sm:gap-2">
            <span className="font-mono-tabular text-base sm:text-lg font-bold text-slate-100">
              {hud.speed}
            </span>
            <span className="text-[10px] sm:text-[11px] text-slate-400 font-mono-tabular">
              u/s · G{hud.gear}
            </span>
          </div>
          {hud.frenzyMode && (
            <span className="inline-flex items-center gap-1 text-xs font-bold text-cyan-400">
              <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
              Frenzy
            </span>
          )}
        </div>

        {viewportMode === 'manual' && (
          <div className="hidden sm:flex px-2.5 py-1 rounded bg-slate-950/85 border border-slate-800 text-[11px] text-slate-300 items-center gap-1.5">
            <Play className="w-3 h-3 text-amber-400" aria-hidden="true" />
            <span>WASD / Arrows Drive · Space Handbrake · F Restart · Finish to set your Human Record</span>
          </div>
        )}
      </div>

      {/* Bottom-right 2D Track + Sensor Minimap (desktop & tablet only so mobile stays clean) */}
      <div className="hidden sm:block absolute bottom-3 right-3">
        <TrackMinimap
          track={track}
          carX={hud.carX}
          carZ={hud.carZ}
          carYaw={hud.carYaw}
          sensors={hud.sensors}
          trajectory={bestTrajectory}
          ghostPose={hud.ghostPose}
        />
      </div>
    </div>
  );
}
