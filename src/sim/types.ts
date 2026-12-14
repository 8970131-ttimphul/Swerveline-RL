export type SurfaceType = 'asphalt' | 'dirt' | 'ice';

export type BiomeType = 'canyon' | 'alpine' | 'highlands' | 'coastal';

export type MapMode = 'daily' | 'random' | 'seeded';

export type CameraMode = 'chase' | 'close' | 'first-person';

export type GameStateMode =
  | 'title'
  | 'playing'
  | 'paused'
  | 'gameover'
  | 'replay';

export type CountdownPhase = 3 | 2 | 1 | 'GO' | null;

export type SpoilerStyle = 'gt' | 'ducktail' | 'rally' | 'none';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface TrackSample {
  index: number;
  s: number; // cumulative arc length from start
  t: number; // normalized [0, 1]
  x: number;
  y: number;
  z: number;
  tx: number; // unit forward tangent
  ty: number;
  tz: number;
  rx: number; // unit right vector (horizontal)
  rz: number;
  nx: number; // surface normal
  ny: number;
  nz: number;
  halfWidth: number;
  surface: SurfaceType;
  isRamp: boolean;
  isRampLip: boolean;
  hasGuardrail: boolean;
}

export interface CheckpointGate {
  index: number;
  sampleIndex: number;
  s: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  rx: number;
  rz: number;
  yaw: number;
  halfWidth: number;
}

export interface TrackProp {
  kind: 'tree' | 'rock' | 'cactus' | 'pillar';
  x: number;
  y: number;
  z: number;
  scale: number;
  rotY: number;
  colorVariant: number;
}

export interface BarrierObject {
  id: string;
  sampleIndex: number;
  side: -1 | 1;
  homeX: number;
  homeY: number;
  homeZ: number;
  homeYaw: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  yaw: number;
  pitch: number;
  roll: number;
  angularVelY: number;
  angularVelZ: number;
  halfWidth: number;
  halfHeight: number;
  halfLength: number;
  knocked: boolean;
}

export interface TrackData {
  seed: string;
  seedHash?: number;
  mode: MapMode;
  biome: BiomeType;
  totalLength: number;
  samples: TrackSample[];
  checkpoints: CheckpointGate[]; // intermediate checkpoints (0..N-1)
  startGate: CheckpointGate;
  finishGate: CheckpointGate;
  barriers: BarrierObject[];
  props: TrackProp[];
  bounds: {
    minX: number;
    maxX: number;
    minZ: number;
    maxZ: number;
    minY: number;
    maxY: number;
  };
  validation: {
    valid: boolean;
    minClearance: number;
    maxSlopeDeg: number;
    rampCount: number;
    surfaceCounts: Record<SurfaceType, number>;
  };
}

export interface SurfaceQueryResult {
  groundY: number;
  nx: number;
  ny: number;
  nz: number;
  surface: SurfaceType;
  onTrack: boolean;
  isRamp: boolean;
  isRampLip: boolean;
  nearestSampleIndex: number;
  nearestProgress: number;
  lateralOffset: number;
  wallPushX: number;
  wallPushZ: number;
  hasGuardrail: boolean;
}

export interface ControlInput {
  throttle: boolean;
  reverse: boolean;
  left: boolean;
  right: boolean;
  handbrake: boolean;
}

export interface VehicleState {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  yaw: number; // radians, 0 faces -Z: forward = (-sin(yaw), 0, -cos(yaw))
  pitch: number;
  roll: number;
  angularVelX: number; // pitch angular velocity (rad/s)
  angularVelY: number; // yaw angular velocity (rad/s)
  angularVelZ: number; // roll angular velocity (rad/s)
  tippedOver: boolean;
  steerAngle: number; // visual front wheel angle
  wheelSpin: number;
  grounded: boolean;
  airTime: number;
  surface: SurfaceType;
  onTrack: boolean;
  forwardSpeed: number; // signed speed along vehicle forward axis
  backwardSpeed: number; // max(0, -forwardSpeed) or -forwardSpeed
  lateralSpeed: number;
  totalSpeed: number;
  frenzyMode: boolean;
  gear: number;
  gearBoostTimer: number;
  rpmNorm: number;
  handbrakeBlend: number;
  drifting: boolean;
  rampBoostCooldown: number;
  nearestSampleIndex: number;
  progress: number;
  wheelCompressions: [number, number, number, number];
  wheelCompressionVels: [number, number, number, number];
  wheelVisualOffsets: [number, number, number, number];
  suspensionHeave: number;
  suspensionHeaveVel: number;
}

export interface GhostFrame {
  t: number;
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  roll: number;
  steerAngle: number;
  frenzyMode: boolean;
  /** Compact 5-bit input key mask (W=1, S=2, A=4, D=8, Space=16). */
  keys?: number;
}

export interface GhostRecording {
  id?: string;
  seed: string;
  timeMs: number;
  carColor: string;
  createdAt: string;
  label?: string;
  frames: GhostFrame[];
}

export interface RaceRecord {
  id: string;
  seed: string;
  mode: MapMode;
  biome: BiomeType;
  timeMs: number;
  dateIso: string;
  usedFrenzy: boolean;
  maxBackwardSpeed: number;
  maxSpeed: number;
  ghost?: GhostRecording;
  remoteRunId?: string;
  syncStatus?: 'local' | 'posted' | 'failed';
}

export interface GarageConfig {
  bodyColor: string;
  accentColor: string;
  rimColor: string;
  spoiler: SpoilerStyle;
}

export interface GameSettings {
  defaultCamera: CameraMode;
  showGhost: boolean;
  soundEnabled: boolean;
  soundVolume: number;
  touchControls: 'auto' | 'on' | 'off';
  speedUnit: 'u' | 'kmh';
}
