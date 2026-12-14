import type { GenerationStats } from '../rl/policy';
import { downsampleHistory } from '../rl/chartDownsample';
import { formatTimeMs } from '../rl/benchmarks';

interface RewardChartProps {
  history: GenerationStats[];
  humanRecordMs: number;
}

export function RewardChart({ history, humanRecordMs }: RewardChartProps) {
  const width = 420;
  const height = 165;
  const padL = 46;
  const padR = 14;
  const padT = 16;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (history.length === 0) {
    return (
      <div className="h-[165px] flex items-center justify-center border border-slate-800 rounded-lg bg-slate-950/60 text-xs text-slate-400">
        Start offline training to plot reward and lap time convergence.
      </div>
    );
  }

  const sampled = downsampleHistory(history, 180);
  const firstGen = history[0].generation;
  const lastGen = history[history.length - 1].generation;
  const minGen = firstGen <= 1 ? 0 : firstGen;
  const maxGen = Math.max(minGen + 10, lastGen);
  const genSpan = Math.max(1, maxGen - minGen);

  const toX = (gen: number) =>
    padL + Math.max(0, Math.min(1, (gen - minGen) / genSpan)) * plotW;

  const meanVals = sampled.map((h) => h.meanReward);
  const bestVals = sampled.map((h) => h.bestReward);
  const minR = Math.min(0, ...meanVals, ...bestVals);
  const maxR = Math.max(500, ...meanVals, ...bestVals);
  const spanR = Math.max(1, maxR - minR);

  const rewardPts = sampled
    .map((h) => {
      const x = toX(h.generation);
      const y = padT + plotH - ((h.meanReward - minR) / spanR) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const bestRewardPts = sampled
    .map((h) => {
      const x = toX(h.generation);
      const y = padT + plotH - ((h.bestReward - minR) / spanR) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  // Secondary scale for Finish Time (ms) across full timed history
  const timed = downsampleHistory(
    history.filter((h) => h.bestTimeMs !== null),
    140
  );
  const maxTimeScale = Math.max(humanRecordMs * 1.45, ...timed.map((h) => h.bestTimeMs || 0));
  const minTimeScale = Math.min(humanRecordMs * 0.55, ...timed.map((h) => h.bestTimeMs || humanRecordMs));
  const timeSpan = Math.max(1000, maxTimeScale - minTimeScale);

  const humanY =
    padT + plotH - ((maxTimeScale - humanRecordMs) / timeSpan) * plotH;

  const timePts = timed
    .map((h) => {
      const x = toX(h.generation);
      const t = h.bestTimeMs ?? maxTimeScale;
      const y = padT + plotH - ((maxTimeScale - t) / timeSpan) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const midGen = Math.round((minGen + maxGen) / 2);

  return (
    <div
      className="border border-slate-800 rounded-lg bg-slate-950/70 p-2.5"
      data-testid="rl-reward-chart"
      data-history-count={history.length}
      data-first-gen={firstGen}
      data-last-gen={lastGen}
    >
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] text-slate-400 mb-1.5">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-0.5 bg-cyan-400 inline-block" />
            Best
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-0.5 bg-slate-500 inline-block" />
            Mean
          </span>
          {timed.length > 0 && (
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-0.5 bg-amber-400 inline-block" />
              Lap Time
            </span>
          )}
        </div>
        <span className="font-mono-tabular text-emerald-400 whitespace-nowrap">
          Target {formatTimeMs(humanRecordMs)}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto block"
        aria-label="RL Training Convergence Chart"
      >
        {/* Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = padT + f * plotH;
          return (
            <line
              key={f}
              x1={padL}
              y1={y}
              x2={width - padR}
              y2={y}
              stroke="#1e293b"
              strokeWidth="1"
            />
          );
        })}

        {/* Y axis labels */}
        <text x={padL - 6} y={padT + 4} textAnchor="end" fill="#64748b" fontSize="9" className="font-mono-tabular">
          {Math.round(maxR)}
        </text>
        <text x={padL - 6} y={padT + plotH} textAnchor="end" fill="#64748b" fontSize="9" className="font-mono-tabular">
          {Math.round(minR)}
        </text>

        {/* X axis labels */}
        <text x={padL} y={height - 6} textAnchor="start" fill="#64748b" fontSize="9" className="font-mono-tabular">
          Gen {minGen}
        </text>
        <text x={padL + plotW * 0.5} y={height - 6} textAnchor="middle" fill="#475569" fontSize="9" className="font-mono-tabular">
          Gen {midGen}
        </text>
        <text x={width - padR} y={height - 6} textAnchor="end" fill="#64748b" fontSize="9" className="font-mono-tabular">
          Gen {maxGen}
        </text>

        {/* Mean reward */}
        <polyline
          points={rewardPts}
          fill="none"
          stroke="#64748b"
          strokeWidth="1.4"
          strokeLinejoin="round"
        />

        {/* Best reward */}
        <polyline
          points={bestRewardPts}
          fill="none"
          stroke="#06b6d4"
          strokeWidth="2"
          strokeLinejoin="round"
        />

        {/* Human record threshold (if lap times exist) */}
        {timed.length > 0 && (
          <>
            <line
              x1={padL}
              y1={Math.max(padT, Math.min(padT + plotH, humanY))}
              x2={width - padR}
              y2={Math.max(padT, Math.min(padT + plotH, humanY))}
              stroke="#10b981"
              strokeWidth="1.2"
              strokeDasharray="4 3"
            />
            <polyline
              points={timePts}
              fill="none"
              stroke="#f59e0b"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          </>
        )}
      </svg>
    </div>
  );
}
