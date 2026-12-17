import { generateTrack } from '../sim/trackGen';
import type { MapMode, TrackData } from '../sim/types';
import {
  evaluatePolicyRollout,
  PARAM_COUNT,
  type PolicyMode,
  type RLModelId,
  type RolloutResult,
  type ShadowCorridorPoint,
} from './policy';

interface WorkerInitMsg {
  type: 'init';
  seed: string;
  mode: MapMode;
  shadowCorridor?: ShadowCorridorPoint[];
}

interface WorkerSetCorridorMsg {
  type: 'setCorridor';
  shadowCorridor?: ShadowCorridorPoint[];
}

interface WorkerEvalBatchMsg {
  type: 'evalBatch';
  jobId: number;
  epoch: number;
  theta: Float32Array;
  sigma: number;
  branchTheta?: Float32Array;
  branchSigma: number;
  mainCount: number;
  policyMode: PolicyMode;
  modelId: RLModelId;
  maxTicks: number;
  bestCheckpointsMs?: number[];
  corridorRelax?: number;
  pairIndices: number[];
  noisesFlat: Float32Array;
}

type InboundMsg = WorkerInitMsg | WorkerSetCorridorMsg | WorkerEvalBatchMsg;

let cachedTrack: TrackData | null = null;
let cachedShadowCorridor: ShadowCorridorPoint[] | undefined = undefined;
const candPlusBuf = new Float32Array(PARAM_COUNT);
const candMinusBuf = new Float32Array(PARAM_COUNT);

self.onmessage = (e: MessageEvent<InboundMsg>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    if (!cachedTrack || cachedTrack.seed !== msg.seed || cachedTrack.mode !== msg.mode) {
      cachedTrack = generateTrack(msg.seed, msg.mode);
    }
    cachedShadowCorridor = msg.shadowCorridor;
    return;
  }

  if (msg.type === 'setCorridor') {
    cachedShadowCorridor = msg.shadowCorridor;
    return;
  }

  if (msg.type === 'evalBatch') {
    if (!cachedTrack) return;
    const {
      jobId,
      epoch,
      theta,
      sigma,
      branchTheta,
      branchSigma,
      mainCount,
      policyMode,
      modelId,
      maxTicks,
      bestCheckpointsMs,
      corridorRelax,
      pairIndices,
      noisesFlat,
    } = msg;

    const plusResults: RolloutResult[] = new Array(pairIndices.length);
    const minusResults: RolloutResult[] = new Array(pairIndices.length);
    const activeCorridor = modelId === 'shadow-v.1.0' ? cachedShadowCorridor : undefined;

    for (let k = 0; k < pairIndices.length; k++) {
      const p = pairIndices[k];
      const isBranch = p >= mainCount && branchTheta !== undefined;
      const base = isBranch ? branchTheta! : theta;
      const s = isBranch ? branchSigma : sigma;
      const offset = k * PARAM_COUNT;
      for (let i = 0; i < PARAM_COUNT; i++) {
        const eps = noisesFlat[offset + i];
        candPlusBuf[i] = base[i] + s * eps;
        candMinusBuf[i] = base[i] - s * eps;
      }

      plusResults[k] = evaluatePolicyRollout(candPlusBuf, cachedTrack, policyMode, {
        maxTicks,
        earlyStop: true,
        bestCheckpointsMs: isBranch ? undefined : bestCheckpointsMs,
        modelId,
        shadowCorridor: activeCorridor,
        corridorRelax,
      });
      minusResults[k] = evaluatePolicyRollout(candMinusBuf, cachedTrack, policyMode, {
        maxTicks,
        earlyStop: true,
        bestCheckpointsMs: isBranch ? undefined : bestCheckpointsMs,
        modelId,
        shadowCorridor: activeCorridor,
        corridorRelax,
      });
    }

    self.postMessage({
      type: 'batchResult',
      jobId,
      epoch,
      pairIndices,
      plusResults,
      minusResults,
    });
  }
};
