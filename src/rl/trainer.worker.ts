import { generateTrack } from '../sim/trackGen';
import type { MapMode, TrackData } from '../sim/types';
import {
  createTrainerState,
  recordPolicyRun,
  stepTrainerGeneration,
  type GenerationStats,
  type PolicyMode,
  type TrainerState,
} from './policy';

interface InitMsg {
  type: 'init';
  seed: string;
  mode: MapMode;
  policyMode: PolicyMode;
  weights?: number[];
}

interface StartMsg {
  type: 'start';
  pairsPerGen?: number;
}

interface PauseMsg {
  type: 'pause';
}

interface StepOnceMsg {
  type: 'step';
  pairsPerGen?: number;
}

interface RecordMsg {
  type: 'record';
}

type WorkerInbound = InitMsg | StartMsg | PauseMsg | StepOnceMsg | RecordMsg;

let track: TrackData | null = null;
let trainer: TrainerState | null = null;
let running = false;
let timerId: ReturnType<typeof setTimeout> | null = null;
let pairsPerGen = 12;

function emitStatus(stats?: GenerationStats, trajectory?: Array<{ x: number; y: number; z: number; yaw: number; frenzyMode: boolean }>) {
  if (!trainer) return;
  self.postMessage({
    type: 'progress',
    generation: trainer.generation,
    bestTimeMs: trainer.bestTimeMs,
    bestProgress: trainer.bestProgress,
    bestReward: trainer.bestReward,
    bestSpeed: trainer.bestSpeed,
    bestTheta: Array.from(trainer.bestTheta),
    stats,
    trajectory,
    running,
  });
}

function runLoopTick() {
  if (!running || !track || !trainer) return;
  const { stats, bestRollout } = stepTrainerGeneration(trainer, track, pairsPerGen);
  emitStatus(stats, bestRollout.trajectory);
  if (running) {
    timerId = setTimeout(runLoopTick, 8);
  }
}

self.onmessage = (e: MessageEvent<WorkerInbound>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    running = false;
    if (timerId) {
      clearTimeout(timerId);
      timerId = null;
    }
    track = generateTrack(msg.seed, msg.mode);
    trainer = createTrainerState(msg.policyMode, 202612);
    if (msg.weights && msg.weights.length === trainer.theta.length) {
      trainer.theta.set(msg.weights);
      trainer.bestTheta.set(msg.weights);
    }
    emitStatus();
    return;
  }

  if (msg.type === 'start') {
    if (!track || !trainer) return;
    pairsPerGen = msg.pairsPerGen ?? 12;
    if (!running) {
      running = true;
      runLoopTick();
    }
    return;
  }

  if (msg.type === 'pause') {
    running = false;
    if (timerId) {
      clearTimeout(timerId);
      timerId = null;
    }
    emitStatus();
    return;
  }

  if (msg.type === 'step') {
    if (!track || !trainer) return;
    const { stats, bestRollout } = stepTrainerGeneration(
      trainer,
      track,
      msg.pairsPerGen ?? 12
    );
    emitStatus(stats, bestRollout.trajectory);
    return;
  }

  if (msg.type === 'record') {
    if (!track || !trainer) return;
    const { run, rollout } = recordPolicyRun(trainer, track);
    self.postMessage({
      type: 'recorded',
      run,
      rollout,
    });
  }
};
