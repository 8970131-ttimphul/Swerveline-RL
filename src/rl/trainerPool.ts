import { generateTrack } from '../sim/trackGen';
import type { GhostRecording, MapMode, TrackData } from '../sim/types';
import {
  applyNesGenerationUpdate,
  buildShadowCorridor,
  computeShadowCorridorRelax,
  computeTrainingMaxTicks,
  createTrainerState,
  generateNesPairNoises,
  PARAM_COUNT,
  prepareGenerationBatchPlan,
  recordPolicyRun,
  recordThetaRun,
  warmupShadowPolicyFromGhost,
  type GenerationStats,
  type PolicyMode,
  type RLModelId,
  type RolloutResult,
  type TrainerState,
  type TrainingAttempt,
} from './policy';
import type { RecordedKeyRun } from './keyRecorder';

export interface PoolProgressPayload {
  modelId: RLModelId;
  generation: number;
  bestTimeMs: number | null;
  bestProgress: number;
  bestReward: number;
  bestSpeed: number;
  bestTheta: Float32Array;
  attempts: TrainingAttempt[];
  branchIndex: number;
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

  init(
    seed: string,
    mode: MapMode,
    policyMode: PolicyMode,
    modelId: RLModelId = 'ttimphul-v1.0',
    seedNum: number = 202612,
    shadowGhost?: GhostRecording | null
  ) {
    this.running = false;
    this.epoch += 1;
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
    this.pendingJobs.clear();
    this.inFlight = false;

    this.track = generateTrack(seed, mode);
    this.trainer = createTrainerState(policyMode, seedNum, modelId);

    if (modelId === 'shadow-v.1.0' && shadowGhost && shadowGhost.frames.length >= 5) {
      warmupShadowPolicyFromGhost(this.trainer, this.track, shadowGhost);
    }

    for (const w of this.workers) {
      w.postMessage({
        type: 'init',
        seed,
        mode,
        shadowCorridor: this.trainer.shadowCorridor,
      });
    }
    this.emitProgress();
  }

  setShadowGhost(shadowGhost: GhostRecording | null) {
    if (!this.trainer || !this.track || this.trainer.modelId !== 'shadow-v.1.0') return;

    if (!shadowGhost || shadowGhost.frames.length < 5) {
      this.trainer.shadowCorridor = undefined;
      for (const w of this.workers) {
        w.postMessage({ type: 'setCorridor', shadowCorridor: undefined });
      }
      return;
    }

    if (this.trainer.generation === 0 && !this.running && !this.inFlight) {
      warmupShadowPolicyFromGhost(this.trainer, this.track, shadowGhost);
      this.emitProgress();
    } else {
      this.trainer.shadowCorridor = buildShadowCorridor(shadowGhost);
    }

    for (const w of this.workers) {
      w.postMessage({
        type: 'setCorridor',
        shadowCorridor: this.trainer.shadowCorridor,
      });
    }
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

  recordTheta(theta: Float32Array, generation?: number) {
    if (!this.track || !this.trainer) return;
    const { run, rollout } = recordThetaRun(
      theta,
      this.track,
      this.trainer.policyMode,
      generation ?? this.trainer.generation,
      this.trainer.modelId,
      this.trainer.shadowCorridor
    );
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
      modelId: this.trainer.modelId,
      generation: this.trainer.generation,
      bestTimeMs: this.trainer.bestTimeMs,
      bestProgress: this.trainer.bestProgress,
      bestReward: this.trainer.bestReward,
      bestSpeed: this.trainer.bestSpeed,
      bestTheta: new Float32Array(this.trainer.bestTheta),
      attempts: [...this.trainer.attempts],
      branchIndex: this.trainer.branchIndex,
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
    const maxTicks = computeTrainingMaxTicks(trainer);
    const corridorRelax = computeShadowCorridorRelax(trainer);
    const plan = prepareGenerationBatchPlan(trainer, pairsCount);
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
              theta: new Float32Array(plan.mainTheta),
              sigma: plan.mainSigma,
              branchTheta: plan.branchTheta ? new Float32Array(plan.branchTheta) : undefined,
              branchSigma: plan.branchSigma,
              mainCount: plan.mainCount,
              policyMode: trainer.policyMode,
              modelId: trainer.modelId,
              maxTicks,
              bestCheckpointsMs: trainer.bestCheckpointsMs,
              corridorRelax,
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
          const isBranch = p >= plan.mainCount && plan.branchTheta !== undefined;
          const base = isBranch ? plan.branchTheta! : plan.mainTheta;
          const sigma = isBranch ? plan.branchSigma : plan.mainSigma;
          const eps = noises[p];
          const candPlus = new Float32Array(PARAM_COUNT);
          const candMinus = new Float32Array(PARAM_COUNT);
          for (let i = 0; i < PARAM_COUNT; i++) {
            candPlus[i] = base[i] + sigma * eps[i];
            candMinus[i] = base[i] - sigma * eps[i];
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
        true,
        plan
      );

      this.emitProgress(stats, bestRollout.trajectory);
    } finally {
      this.inFlight = false;
    }
  }
}
