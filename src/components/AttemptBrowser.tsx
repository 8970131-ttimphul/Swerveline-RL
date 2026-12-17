import { useMemo, useState } from 'react';
import { Eye, RotateCcw, Video } from 'lucide-react';
import { formatTimeMs } from '../rl/benchmarks';
import type { RLModelId, TrainingAttempt } from '../rl/policy';

type AttemptFilter = 'all' | 'finished' | 'offroad';

interface AttemptBrowserProps {
  attempts: TrainingAttempt[];
  modelId: RLModelId;
  branchIndex: number;
  previewAttemptId: string | null;
  onPreviewAttempt: (attemptId: string | null) => void;
  onRecordAttempt: (attempt: TrainingAttempt) => void;
}

export function AttemptBrowser({
  attempts,
  modelId,
  branchIndex,
  previewAttemptId,
  onPreviewAttempt,
  onRecordAttempt,
}: AttemptBrowserProps) {
  const [filter, setFilter] = useState<AttemptFilter>('all');

  const filtered = useMemo(() => {
    if (filter === 'finished') {
      return attempts.filter((a) => a.finished);
    }
    if (filter === 'offroad') {
      return attempts.filter((a) => a.offTrackPct >= 20);
    }
    return attempts;
  }, [attempts, filter]);

  const finishedCount = useMemo(
    () => attempts.filter((a) => a.finished).length,
    [attempts]
  );

  return (
    <section
      aria-label="Training Attempt Browser"
      data-testid="attempt-browser"
      className="rounded-xl border border-slate-800 bg-slate-900/50 px-4 py-3.5 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-baseline gap-2.5">
          <h2 className="font-display text-sm font-bold text-slate-100">
            Attempt Browser
          </h2>
          <span className="font-mono-tabular text-xs text-slate-400">
            {attempts.length} captured · {finishedCount} finished
            {modelId === 'shadow-v.1.0' ? ` · Branch #${branchIndex}` : ''}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {previewAttemptId && (
            <button
              type="button"
              data-testid="return-live-best-btn"
              onClick={() => onPreviewAttempt(null)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-cyan-500/15 border border-cyan-500/40 text-cyan-300 text-xs font-semibold hover:bg-cyan-500/25 whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3 h-3" aria-hidden="true" />
              <span>Return to Live Best</span>
            </button>
          )}

          <div className="flex items-center p-0.5 rounded-lg bg-slate-950 border border-slate-800">
            {(
              [
                { id: 'all', label: 'All' },
                { id: 'finished', label: 'Finished' },
                { id: 'offroad', label: 'Off-Road' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`px-2 py-1 rounded text-[11px] font-semibold whitespace-nowrap shrink-0 ${
                  filter === tab.id
                    ? 'bg-slate-800 text-amber-400'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="py-4 text-center text-xs text-slate-500 border-t border-slate-800/80">
          {attempts.length === 0
            ? 'Start training or step a generation to capture distinct route attempts.'
            : 'No captured attempts match this filter yet.'}
        </div>
      ) : (
        <div className="overflow-x-auto max-h-56 overflow-y-auto border-t border-slate-800/80">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-900 text-[11px] text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-3 font-medium">Time</th>
                <th className="py-2 pr-3 font-medium">CP</th>
                <th className="py-2 pr-3 font-medium">Peak</th>
                <th className="py-2 pr-3 font-medium">Off-Road</th>
                <th className="py-2 pr-3 font-medium">Route</th>
                <th className="py-2 text-right font-medium">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filtered.map((att) => {
                const isActive = previewAttemptId === att.id;
                return (
                  <tr
                    key={att.id}
                    data-testid={`attempt-row-${att.id}`}
                    className={isActive ? 'bg-cyan-950/30' : 'hover:bg-slate-800/35'}
                  >
                    <td className="py-2 pr-3 font-mono-tabular font-semibold whitespace-nowrap">
                      <span className={att.finished ? 'text-emerald-400' : 'text-slate-300'}>
                        {att.finished ? formatTimeMs(att.timeMs) : `DNF ${(att.maxProgress * 100).toFixed(0)}%`}
                      </span>
                    </td>
                    <td className="py-2 pr-3 font-mono-tabular text-slate-300 whitespace-nowrap">
                      {att.checkpointsPassed}/{att.totalCheckpoints}
                    </td>
                    <td className="py-2 pr-3 font-mono-tabular text-slate-300 whitespace-nowrap">
                      {Math.round(att.maxSpeed)} u/s
                    </td>
                    <td className="py-2 pr-3 font-mono-tabular text-slate-300 whitespace-nowrap">
                      {att.offTrackPct}%
                    </td>
                    <td className="py-2 pr-3 text-slate-400 whitespace-nowrap">
                      <span>{att.branchLabel}</span>
                      <span aria-hidden="true"> · </span>
                      <span className="font-mono-tabular">Gen {att.generation}</span>
                    </td>
                    <td className="py-2 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => onPreviewAttempt(isActive ? null : att.id)}
                          className={`inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-semibold whitespace-nowrap shrink-0 ${
                            isActive
                              ? 'bg-cyan-500 text-slate-950'
                              : 'bg-slate-800 hover:bg-slate-700 text-slate-200'
                          }`}
                        >
                          <Eye className="w-3 h-3" aria-hidden="true" />
                          <span>{isActive ? 'Previewing' : 'Preview'}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => onRecordAttempt(att)}
                          title="Record deterministic 60Hz key run from this attempt"
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-950 hover:bg-slate-800 border border-slate-700 text-[11px] font-semibold text-cyan-300 whitespace-nowrap shrink-0"
                        >
                          <Video className="w-3 h-3" aria-hidden="true" />
                          <span>Record 60Hz</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
