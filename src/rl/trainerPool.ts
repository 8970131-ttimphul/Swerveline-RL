import { generateTrack } from '../sim/trackGen';
import type { MapMode, TrackData } from '../sim/types';
import {
  applyNesGenerationUpdate,
  computeTrainingMaxTicks,
  createTrainerState,
  generateNesPairNoises,
  PARAM_COUNT,
  recordPolicyRun,
  type GenerationStats,
  type PolicyMode,
  type RolloutResult,
  type TrainerState,
} from './policy';
import type { RecordedKeyRun } from './keyRecorder';

export interface PoolProgressPayload {
  generation: number;
  bestTimeMs: number | null;
  bestProgress: number;
  bestReward: number;
  bestSpeed: number;
  bestTheta: Float32Array;
  stats?: GenerationStats;
  trajectory?: Array<{ x: number; y: number; z: number; yaw: number; frenzyMode: boolean }>;
  running: boolean;
  workerCount: number;
}

interface BatchResultMsg {
  type: 'batchResult';
  jobId: number;
  epoch: number;
  pairIndices: number[];
  plusResults: RolloutResult[];
  minusResults: RolloutResult[];
}

export class ParallelTrainerPool {
  private workers: Worker[] = [];
  private track: TrackData | null = null;
  private trainer: TrainerState | null = null;
  private running = false;
  private inFlight = false;
  private epoch = 0;
  private nextJobId = 1;
  private pairsPerGen = 12;
  private timerId: ReturnType<typeof setTimeout> | null = null;
  private pendingJobs = new Map<number, (msg: BatchResultMsg) => void>();

  private onProgress: (payload: PoolProgressPayload) => void;
  private onRecorded: (run: RecordedKeyRun, rollout: RolloutResult) => void;

  constructor(
    onProgress: (payload: PoolProgressPayload) => void,
    onRecorded: (run: RecordedKeyRun, rollout: RolloutResult) => void
  ) {
    this.onProgress = onProgress;
    this.onRecorded = onRecorded;

    const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
    const poolSize = Math.max(2, Math.min(8, cores));
    for (let i = 0; i < poolSize; i++) {
      const worker = new Worker(new URL('./rollout.worker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (e: MessageEvent<BatchResultMsg>) => {
        if (e.data?.type === 'batchResult') {
          const resolve = this.pendingJobs.get(e.data.jobId);
          if (resolve) {
            this.pendingJobs.delete(e.data.jobId);
            resolve(e.data);
          }
        }
      };
      this.workers.push(worker);
    }
  }

  get workerCount(): number {
    return this.workers.length;
  }

  init(seed: string, mode: MapMode, policyMode: PolicyMode, seedNum: number = 202612) {
    this.running = false;
    this.epoch += 1;
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
    this.pendingJobs.clear();
    this.inFlight = false;

    this.track = generateTrack(seed, mode);
    this.trainer = createTrainerState(policyMode, seedNum);

    for (const w of this.workers) {
      w.postMessage({ type: 'init', seed, mode });
    }
    this.emitProgress();
  }

  start(pairsPerGen: number) {
    if (!this.track || !this.trainer) return;
    this.pairsPerGen = pairsPerGen;
    if (!this.running) {
      this.running = true;
      this.emitProgress();
      void this.runLoop();
    }
  }

  pause() {
    this.running = false;
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
    this.emitProgress();
  }

  async stepOnce(pairsPerGen: number) {
    if (!this.track || !this.trainer || this.running || this.inFlight) return;
    this.pairsPerGen = pairsPerGen;
    await this.executeGeneration();
  }

  record() {
    if (!this.track || !this.trainer) return;
    const { run, rollout } = recordPolicyRun(this.trainer, this.track);
    this.onRecorded(run, rollout);
  }

  dispose() {
    this.running = false;
    this.epoch += 1;
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
    this.pendingJobs.clear();
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers = [];
  }

  private emitProgress(stats?: GenerationStats, trajectory?: PoolProgressPayload['trajectory']) {
    if (!this.trainer) return;
    this.onProgress({
      generation: this.trainer.generation,
      bestTimeMs: this.trainer.bestTimeMs,
      bestProgress: this.trainer.bestProgress,
      bestReward: this.trainer.bestReward,
      bestSpeed: this.trainer.bestSpeed,
      bestTheta: new Float32Array(this.trainer.bestTheta),
      stats,
      trajectory,
      running: this.running,
      workerCount: this.workers.length,
    });
  }

  private async runLoop() {
    while (this.running && this.track && this.trainer) {
      await this.executeGeneration();
      if (!this.running) break;
      await new Promise<void>((resolve) => {
        this.timerId = setTimeout(() => {
          this.timerId = null;
          resolve();
        }, 0);
      });
    }
  }

  private async executeGeneration() {
    const track = this.track;
    const trainer = this.trainer;
    if (!track || !trainer || this.inFlight) return;

    this.inFlight = true;
    const runEpoch = this.epoch;
    const pairsCount = this.pairsPerGen;
    const sigma = trainer.sigma;
    const maxTicks = computeTrainingMaxTicks(trainer);
    const thetaSnapshot = new Float32Array(trainer.theta);
    const noises = generateNesPairNoises(trainer, pairsCount);

    try {
      const activeWorkers = Math.min(this.workers.length, pairsCount);
      const chunks: number[][] = Array.from({ length: activeWorkers }, () => []);
      for (let p = 0; p < pairsCount; p++) {
        chunks[p % activeWorkers].push(p);
      }

      const promises = chunks.map((pairIndices, workerIdx) => {
        const noisesFlat = new Float32Array(pairIndices.length * PARAM_COUNT);
        for (let k = 0; k < pairIndices.length; k++) {
          noisesFlat.set(noises[pairIndices[k]], k * PARAM_COUNT);
        }
        const jobId = this.nextJobId++;
        return new Promise<BatchResultMsg>((resolve) => {
          this.pendingJobs.set(jobId, resolve);
          this.workers[workerIdx].postMessage(
            {
              type: 'evalBatch',
              jobId,
              epoch: runEpoch,
              theta: new Float32Array(thetaSnapshot),
              sigma,
              policyMode: trainer.policyMode,
              maxTicks,
              bestCheckpointsMs: trainer.bestCheckpointsMs,
              pairIndices,
              noisesFlat,
            },
            [noisesFlat.buffer]
          );
        });
      });

      const batchResults = await Promise.all(promises);
      if (runEpoch !== this.epoch || this.trainer !== trainer || this.track !== track) {
        return;
      }

      const pairRollouts: Array<{
        plus: RolloutResult;
        minus: RolloutResult;
        candPlus: Float32Array;
        candMinus: Float32Array;
      }> = new Array(pairsCount);

      for (const batch of batchResults) {
        for (let k = 0; k < batch.pairIndices.length; k++) {
          const p = batch.pairIndices[k];
          const eps = noises[p];
          const candPlus = new Float32Array(PARAM_COUNT);
          const candMinus = new Float32Array(PARAM_COUNT);
          for (let i = 0; i < PARAM_COUNT; i++) {
            candPlus[i] = thetaSnapshot[i] + sigma * eps[i];
            candMinus[i] = thetaSnapshot[i] - sigma * eps[i];
          }
          pairRollouts[p] = {
            plus: batch.plusResults[k],
            minus: batch.minusResults[k],
            candPlus,
            candMinus,
          };
        }
      }

      const { stats, bestRollout } = applyNesGenerationUpdate(
        trainer,
        track,
        pairsCount,
        noises,
        pairRollouts,
        true
      );

      this.emitProgress(stats, bestRollout.trajectory);
    } finally {
      this.inFlight = false;
    }
  }
}
