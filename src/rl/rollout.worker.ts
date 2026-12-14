import { generateTrack } from '../sim/trackGen';
import type { MapMode, TrackData } from '../sim/types';
import {
  evaluatePolicyRollout,
  PARAM_COUNT,
  type PolicyMode,
  type RolloutResult,
} from './policy';

interface WorkerInitMsg {
  type: 'init';
  seed: string;
  mode: MapMode;
}

interface WorkerEvalBatchMsg {
  type: 'evalBatch';
  jobId: number;
  epoch: number;
  theta: Float32Array;
  sigma: number;
  policyMode: PolicyMode;
  maxTicks: number;
  bestCheckpointsMs?: number[];
  pairIndices: number[];
  noisesFlat: Float32Array;
}

type InboundMsg = WorkerInitMsg | WorkerEvalBatchMsg;

let cachedTrack: TrackData | null = null;
const candPlusBuf = new Float32Array(PARAM_COUNT);
const candMinusBuf = new Float32Array(PARAM_COUNT);

self.onmessage = (e: MessageEvent<InboundMsg>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    if (!cachedTrack || cachedTrack.seed !== msg.seed || cachedTrack.mode !== msg.mode) {
      cachedTrack = generateTrack(msg.seed, msg.mode);
    }
    return;
  }

  if (msg.type === 'evalBatch') {
    if (!cachedTrack) return;
    const {
      jobId,
      epoch,
      theta,
      sigma,
      policyMode,
      maxTicks,
      bestCheckpointsMs,
      pairIndices,
      noisesFlat,
    } = msg;

    const plusResults: RolloutResult[] = new Array(pairIndices.length);
    const minusResults: RolloutResult[] = new Array(pairIndices.length);

    for (let k = 0; k < pairIndices.length; k++) {
      const offset = k * PARAM_COUNT;
      for (let i = 0; i < PARAM_COUNT; i++) {
        const eps = noisesFlat[offset + i];
        candPlusBuf[i] = theta[i] + sigma * eps;
        candMinusBuf[i] = theta[i] - sigma * eps;
      }

      plusResults[k] = evaluatePolicyRollout(candPlusBuf, cachedTrack, policyMode, {
        maxTicks,
        earlyStop: true,
        bestCheckpointsMs,
      });
      minusResults[k] = evaluatePolicyRollout(candMinusBuf, cachedTrack, policyMode, {
        maxTicks,
        earlyStop: true,
        bestCheckpointsMs,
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
