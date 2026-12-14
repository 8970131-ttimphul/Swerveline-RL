import { useMemo, useState } from 'react';
import { ArrowUpRight, Play, RefreshCw, Trash2 } from 'lucide-react';
import { formatTimeMs, type HumanBenchmark } from '../rl/benchmarks';
import type { RecordedKeyRun } from '../rl/keyRecorder';
import {
  aggregateTrackWorldRecords,
  type LiveLeaderboardRun,
} from '../rl/leaderboardSync';

export type LiveSyncStatus = 'loading' | 'synced' | 'error';

interface RecordsViewProps {
  benchmarks: Record<string, HumanBenchmark>;
  aiRuns: RecordedKeyRun[];
  liveRuns: LiveLeaderboardRun[];
  liveSyncStatus: LiveSyncStatus;
  liveSyncError: string | null;
  activeSeed: string;
  onRefreshLive: () => void;
  onLoadSeedInLab: (seed: string, mode?: 'daily' | 'seeded' | 'random') => void;
  onInspectRun: (run: RecordedKeyRun) => void;
  onDeleteRun: (runId: string) => void;
  onUpdateHumanBenchmark: (seed: string, timeMs: number, driverName: string) => void;
}

const SOURCE_LABELS: Record<HumanBenchmark['source'], string> = {
  live: 'Live WR',
  manual: 'Manual PB',
  custom: 'Custom',
  preset: 'Est. Baseline',
};

export function RecordsView({
  benchmarks,
  aiRuns,
  liveRuns,
  liveSyncStatus,
  liveSyncError,
  activeSeed,
  onRefreshLive,
  onLoadSeedInLab,
  onInspectRun,
  onDeleteRun,
  onUpdateHumanBenchmark,
}: RecordsViewProps) {
  const [editSeed, setEditSeed] = useState(activeSeed);
  const [editSeconds, setEditSeconds] = useState('26.500');
  const [editDriver, setEditDriver] = useState('Human Record');
  const [liveFilter, setLiveFilter] = useState('');

  const benchmarkList = Object.values(benchmarks);

  const liveWorldRecords = useMemo(() => {
    const bySeed = aggregateTrackWorldRecords(liveRuns);
    const list = Object.values(bySeed).sort((a, b) => b.createdAtMs - a.createdAtMs);
    const q = liveFilter.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (r) =>
        r.seed.toLowerCase().includes(q) ||
        r.playerName.toLowerCase().includes(q) ||
        r.biome.toLowerCase().includes(q)
    );
  }, [liveRuns, liveFilter]);

  const handleSaveBenchmark = (e: React.FormEvent) => {
    e.preventDefault();
    const sec = parseFloat(editSeconds);
    if (!editSeed.trim() || !Number.isFinite(sec) || sec <= 1) return;
    onUpdateHumanBenchmark(
      editSeed.trim(),
      Math.round(sec * 1000),
      editDriver.trim() || 'Human Record'
    );
  };

  return (
    <div className="space-y-8">
      {/* Live Community Leaderboard from swervle-fake2.vercel.app */}
      <section
        className="border border-slate-800 rounded-xl bg-slate-900/50 overflow-hidden"
        data-testid="live-leaderboard-section"
      >
        <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-xl font-bold text-slate-100">
              Live Community Records
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 flex flex-wrap items-center gap-1.5">
              <span>Fetched from swervle-fake2.vercel.app public leaderboard</span>
              <span aria-hidden="true">·</span>
              {liveSyncStatus === 'loading' && <span>Syncing...</span>}
              {liveSyncStatus === 'synced' && (
                <span className="text-emerald-400">
                  {liveWorldRecords.length} track WRs ({liveRuns.length} runs)
                </span>
              )}
              {liveSyncStatus === 'error' && (
                <span className="text-amber-400">
                  {liveSyncError || 'Offline fallback'}
                </span>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              aria-label="Filter live tracks"
              value={liveFilter}
              onChange={(e) => setLiveFilter(e.target.value)}
              placeholder="Filter seed or driver..."
              className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-100 w-44"
            />
            <button
              type="button"
              onClick={onRefreshLive}
              disabled={liveSyncStatus === 'loading'}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-xs font-semibold text-slate-100 whitespace-nowrap shrink-0"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${liveSyncStatus === 'loading' ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {liveSyncStatus === 'loading' && liveRuns.length === 0 ? (
          <div className="p-5 space-y-2.5">
            {[0, 1, 2].map((idx) => (
              <div
                key={idx}
                className="h-10 rounded bg-slate-800/40 animate-pulse"
              />
            ))}
          </div>
        ) : liveWorldRecords.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-400">
            {liveFilter
              ? 'No live community tracks match that filter.'
              : 'No public human runs returned yet. You can still train presets or enter a custom target below.'}
          </div>
        ) : (
          <div className="overflow-x-auto max-h-[340px] overflow-y-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead className="bg-slate-950 text-xs text-slate-400 sticky top-0">
                <tr className="border-b border-slate-800">
                  <th className="py-3 px-5 font-semibold">Seed</th>
                  <th className="py-3 px-4 font-semibold">Biome</th>
                  <th className="py-3 px-4 font-semibold">WR Holder</th>
                  <th className="py-3 px-4 font-semibold">Human WR</th>
                  <th className="py-3 px-4 font-semibold">Replay</th>
                  <th className="py-3 px-5 font-semibold text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {liveWorldRecords.slice(0, 40).map((run) => (
                  <tr key={run.id} className="hover:bg-slate-800/35">
                    <td className="py-2.5 px-5 font-mono-tabular font-semibold text-slate-100">
                      {run.seed}
                    </td>
                    <td className="py-2.5 px-4 capitalize text-slate-300 text-xs">
                      {run.biome}
                    </td>
                    <td className="py-2.5 px-4 text-xs text-slate-200">
                      {run.playerName}
                    </td>
                    <td className="py-2.5 px-4 font-mono-tabular font-semibold text-emerald-400">
                      {formatTimeMs(run.timeMs)}
                    </td>
                    <td className="py-2.5 px-4 text-xs text-slate-400">
                      {run.hasGhost ? '3D Ghost' : 'Time Only'}
                    </td>
                    <td className="py-2.5 px-5 text-right">
                      <button
                        type="button"
                        onClick={() => onLoadSeedInLab(run.seed, run.mode)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap"
                      >
                        <span>Race Ghost</span>
                        <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Human Benchmark Targets Table */}
      <section className="border border-slate-800 rounded-xl bg-slate-900/50 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-xl font-bold text-slate-100">
              Track Benchmarks vs AI Agent
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Active targets (live WRs, manual laps, or local baseline estimates)
            </p>
          </div>

          <form onSubmit={handleSaveBenchmark} className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              aria-label="Track seed"
              value={editSeed}
              onChange={(e) => setEditSeed(e.target.value)}
              placeholder="Seed..."
              className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs font-mono-tabular text-slate-100 w-36"
            />
            <input
              type="text"
              aria-label="Driver name"
              value={editDriver}
              onChange={(e) => setEditDriver(e.target.value)}
              placeholder="Driver name"
              className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs text-slate-100 w-32"
            />
            <input
              type="number"
              step="0.001"
              min="1"
              aria-label="Human target seconds"
              value={editSeconds}
              onChange={(e) => setEditSeconds(e.target.value)}
              placeholder="Sec (e.g. 26.5)"
              className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs font-mono-tabular text-slate-100 w-28"
            />
            <button
              type="submit"
              className="px-3.5 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-bold whitespace-nowrap shrink-0"
            >
              Set Human Target
            </button>
          </form>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead className="bg-slate-950 text-xs text-slate-400">
              <tr className="border-b border-slate-800">
                <th className="py-3 px-5 font-semibold">Seed</th>
                <th className="py-3 px-4 font-semibold">Biome</th>
                <th className="py-3 px-4 font-semibold">Human Record</th>
                <th className="py-3 px-4 font-semibold">Best AI Run</th>
                <th className="py-3 px-4 font-semibold text-right">Delta</th>
                <th className="py-3 px-5 font-semibold text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {benchmarkList.map((b) => {
                const matchingRuns = aiRuns
                  .filter((r) => r.seed === b.seed && r.policyMode !== 'human')
                  .sort((a, z) => a.timeMs - z.timeMs);
                const bestAi = matchingRuns[0] ?? null;
                const deltaMs = bestAi ? bestAi.timeMs - b.humanTimeMs : null;
                const beaten = deltaMs !== null && deltaMs < 0;

                return (
                  <tr key={b.seed} className="hover:bg-slate-800/35">
                    <td className="py-3 px-5">
                      <div className="font-mono-tabular font-semibold text-slate-100">{b.seed}</div>
                      <div className="text-xs text-slate-400">
                        {b.label} · {b.driverName} ·{' '}
                        <span className={b.source === 'live' ? 'text-emerald-400' : 'text-slate-400'}>
                          {SOURCE_LABELS[b.source]}
                        </span>
                      </div>
                    </td>
                    <td className="py-3 px-4 capitalize text-slate-300 text-xs">{b.biome}</td>
                    <td className="py-3 px-4 font-mono-tabular text-slate-200">
                      {formatTimeMs(b.humanTimeMs)}
                    </td>
                    <td className="py-3 px-4 font-mono-tabular">
                      {bestAi ? (
                        <span className={beaten ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                          {formatTimeMs(bestAi.timeMs)}
                        </span>
                      ) : (
                        <span className="text-slate-500">Not trained yet</span>
                      )}
                    </td>
                    <td className="py-3 px-4 font-mono-tabular text-right text-xs">
                      {deltaMs !== null ? (
                        <span className={beaten ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                          {deltaMs > 0 ? `+${(deltaMs / 1000).toFixed(3)}s` : `${(deltaMs / 1000).toFixed(3)}s BEATEN`}
                        </span>
                      ) : (
                        <span className="text-slate-600">—</span>
                      )}
                    </td>
                    <td className="py-3 px-5 text-right">
                      <button
                        type="button"
                        onClick={() => onLoadSeedInLab(b.seed)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap"
                      >
                        <span>Train Seed</span>
                        <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Recorded Runs History */}
      <section className="border border-slate-800 rounded-xl bg-slate-900/50 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800">
          <h3 className="font-display text-lg font-bold text-slate-100">
            Saved Key Runs ({aiRuns.length})
          </h3>
        </div>
        {aiRuns.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-400">
            No recorded runs yet. Train an AI policy or drive a manual lap in the Training Lab to save runs here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead className="bg-slate-950 text-xs text-slate-400">
                <tr className="border-b border-slate-800">
                  <th className="py-2.5 px-5 font-semibold">Seed</th>
                  <th className="py-2.5 px-4 font-semibold">Driver / Mode</th>
                  <th className="py-2.5 px-4 font-semibold">Finish Time</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Peak Speed</th>
                  <th className="py-2.5 px-4 font-semibold text-right">Key Spans</th>
                  <th className="py-2.5 px-5 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {aiRuns.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-800/35">
                    <td className="py-2.5 px-5 font-mono-tabular text-slate-100">{r.seed}</td>
                    <td className="py-2.5 px-4 text-xs text-slate-300">
                      {r.policyMode === 'human'
                        ? 'Human Manual'
                        : `RL ${r.policyMode === 'frenzy' ? 'Frenzy' : 'Forward'} · Gen ${r.generation}`}
                    </td>
                    <td className="py-2.5 px-4 font-mono-tabular font-bold text-amber-400">
                      {formatTimeMs(r.timeMs)}
                    </td>
                    <td className="py-2.5 px-4 font-mono-tabular text-right text-slate-300">
                      {Math.round(r.maxSpeed)} u/s
                    </td>
                    <td className="py-2.5 px-4 font-mono-tabular text-right text-slate-400">
                      {r.spans.length}
                    </td>
                    <td className="py-2.5 px-5 text-right space-x-2">
                      <button
                        type="button"
                        onClick={() => onInspectRun(r)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-100"
                      >
                        <Play className="w-3 h-3 text-cyan-400" aria-hidden="true" />
                        <span>Inspect Keys</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteRun(r.id)}
                        aria-label={`Delete run ${r.seed}`}
                        className="inline-flex items-center p-1.5 rounded bg-slate-900 hover:bg-rose-950/60 text-slate-400 hover:text-rose-300"
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
