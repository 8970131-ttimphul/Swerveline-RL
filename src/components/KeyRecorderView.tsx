import { useMemo, useState } from 'react';
import { Check, Copy, Download, Play, ShieldCheck } from 'lucide-react';
import { generateTrack } from '../sim/trackGen';
import {
  formatKeyMask,
  KEY_BITS,
  verifyRecordedKeyRun,
  type RecordedKeyRun,
  type VerificationResult,
} from '../rl/keyRecorder';
import { formatTimeMs } from '../rl/benchmarks';
import { downloadExtensionZip } from '../rl/extensionBuilder';

interface KeyRecorderViewProps {
  runs: RecordedKeyRun[];
  selectedRunId: string | null;
  onSelectRun: (id: string) => void;
  onWatchInLab: (run: RecordedKeyRun) => void;
  onGoToLab: () => void;
}

const CHANNELS = [
  { bit: KEY_BITS.W, label: 'W · Throttle', color: '#f59e0b' },
  { bit: KEY_BITS.A, label: 'A · Steer Left', color: '#06b6d4' },
  { bit: KEY_BITS.D, label: 'D · Steer Right', color: '#38bdf8' },
  { bit: KEY_BITS.S, label: 'S · Brake / Frenzy', color: '#f43f5e' },
  { bit: KEY_BITS.SPACE, label: 'SPC · Handbrake', color: '#a855f7' },
];

export function KeyRecorderView({
  runs,
  selectedRunId,
  onSelectRun,
  onWatchInLab,
  onGoToLab,
}: KeyRecorderViewProps) {
  const [verification, setVerification] = useState<VerificationResult | null>(null);
  const [copied, setCopied] = useState(false);

  const selectedRun = useMemo(
    () => runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null,
    [runs, selectedRunId]
  );

  const handleVerify = () => {
    if (!selectedRun) return;
    const track = generateTrack(selectedRun.seed, selectedRun.mode);
    const res = verifyRecordedKeyRun(selectedRun, track);
    setVerification(res);
  };

  const handleDownloadJson = () => {
    if (!selectedRun) return;
    const blob = new Blob([JSON.stringify(selectedRun, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `swerveline-keys-${selectedRun.seed.toLowerCase()}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleCopyJson = async () => {
    if (!selectedRun) return;
    await navigator.clipboard.writeText(JSON.stringify(selectedRun));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  if (!selectedRun) {
    return (
      <div className="max-w-3xl mx-auto py-16 text-center border border-slate-800 rounded-xl bg-slate-900/50 px-6">
        <h2 className="font-display text-2xl font-bold text-slate-100">
          No Key Input Runs Recorded Yet
        </h2>
        <p className="mt-2 text-sm text-slate-400 max-w-md mx-auto">
          Train an offline reinforcement learning driver in the Training Lab and click Record AI Key Run to capture its frame-accurate 60Hz key inputs.
        </p>
        <button
          type="button"
          onClick={onGoToLab}
          className="mt-6 px-5 py-2.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-sm transition-colors"
        >
          Open Training Lab
        </button>
      </div>
    );
  }

  const totalMs = Math.max(1000, selectedRun.totalTicks * selectedRun.fixedDt * 1000);

  return (
    <div className="space-y-6">
      {/* Run Selector & Actions */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800">
        <div className="flex items-center gap-4">
          <div>
            <label htmlFor="run-select" className="block text-xs text-slate-400 mb-1">
              Recorded Key Run
            </label>
            <select
              id="run-select"
              value={selectedRun.id}
              onChange={(e) => {
                onSelectRun(e.target.value);
                setVerification(null);
              }}
              className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-100 font-mono-tabular"
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.seed} · {formatTimeMs(r.timeMs)} · {r.policyMode.toUpperCase()} (Gen {r.generation})
                </option>
              ))}
            </select>
          </div>

          <div className="hidden sm:flex items-center gap-3 text-xs text-slate-400 pt-5">
            <span className="font-mono-tabular text-slate-200">{selectedRun.totalTicks} ticks (60Hz)</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular">{selectedRun.spans.length} key spans</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular">Peak {Math.round(selectedRun.maxSpeed)} u/s</span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleVerify}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap shrink-0"
          >
            <ShieldCheck className="w-4 h-4 text-emerald-400" aria-hidden="true" />
            <span>Verify Deterministic Replay</span>
          </button>

          <button
            type="button"
            onClick={() => onWatchInLab(selectedRun)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap shrink-0"
          >
            <Play className="w-3.5 h-3.5 text-amber-400" aria-hidden="true" />
            <span>Watch in 3D</span>
          </button>

          <button
            type="button"
            onClick={handleCopyJson}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap shrink-0"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" /> : <Copy className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />}
            <span>{copied ? 'Copied JSON' : 'Copy JSON'}</span>
          </button>

          <button
            type="button"
            onClick={handleDownloadJson}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
            <span>Export JSON</span>
          </button>

          <button
            type="button"
            onClick={() => downloadExtensionZip(selectedRun)}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-bold whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Bundle in Chrome Extension</span>
          </button>
        </div>
      </div>

      {/* Verification Output Banner */}
      {verification && (
        <div
          data-testid="replay-verification-result"
          className={`p-4 rounded-lg border flex flex-wrap items-center justify-between gap-4 ${
            verification.matches
              ? 'bg-emerald-950/40 border-emerald-500/50 text-emerald-200'
              : 'bg-rose-950/40 border-rose-500/50 text-rose-200'
          }`}
        >
          <div className="text-sm font-medium">
            {verification.matches
              ? `Deterministic replay verified: finished in ${formatTimeMs(verification.verifiedTimeMs)} (${verification.driftMs}ms drift, ${verification.checkpointsPassed}/${verification.totalCheckpoints} checkpoints).`
              : `Replay mismatch: reached ${verification.checkpointsPassed}/${verification.totalCheckpoints} checkpoints, drift ${verification.driftMs}ms.`}
          </div>
          <span className="font-mono-tabular text-xs font-bold">
            {verification.matches ? 'PASS · 0-DRIFT PARITY' : 'MISMATCH'}
          </span>
        </div>
      )}

      {/* 5-Channel Key Input Timeline Piano-Roll */}
      <div className="border border-slate-800 rounded-xl bg-slate-900/50 p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="font-display text-lg font-bold text-slate-100">
              60Hz Key Input Timeline
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Exact keystroke intervals injected into Swerveline at {formatTimeMs(totalMs)} total duration
            </p>
          </div>
          <span className="font-mono-tabular text-sm font-bold text-amber-400">
            Finish {formatTimeMs(selectedRun.timeMs)}
          </span>
        </div>

        <div className="space-y-3">
          {CHANNELS.map((ch) => (
            <div key={ch.bit} className="grid grid-cols-[140px_1fr] items-center gap-3">
              <span className="text-xs font-mono-tabular text-slate-300 truncate">
                {ch.label}
              </span>
              <div className="relative h-6 rounded bg-slate-950 border border-slate-800 overflow-hidden">
                {/* Checkpoint split vertical markers */}
                {selectedRun.checkpointsMs.map((cpMs, idx) => (
                  <div
                    key={idx}
                    style={{ left: `${(cpMs / totalMs) * 100}%` }}
                    className="absolute top-0 bottom-0 w-px bg-slate-700/80 z-10"
                    title={`CP ${idx + 1} at ${formatTimeMs(cpMs)}`}
                  />
                ))}

                {/* Active key spans */}
                {selectedRun.spans
                  .filter((sp) => (sp.mask & ch.bit) !== 0)
                  .map((sp, i) => {
                    const leftPct = (sp.startMs / totalMs) * 100;
                    const widthPct = Math.max(0.25, ((sp.endMs - sp.startMs) / totalMs) * 100);
                    return (
                      <div
                        key={i}
                        style={{
                          left: `${leftPct}%`,
                          width: `${widthPct}%`,
                          backgroundColor: ch.color,
                        }}
                        className="absolute top-1 bottom-1 rounded-[2px]"
                        title={`${ch.label}: ${formatTimeMs(sp.startMs)} → ${formatTimeMs(sp.endMs)}`}
                      />
                    );
                  })}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Key Span Log Table */}
      <div className="border border-slate-800 rounded-xl bg-slate-900/50 overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between">
          <h3 className="font-display text-base font-bold text-slate-100">
            Compressed Keystroke Spans ({selectedRun.spans.length})
          </h3>
          <span className="text-xs text-slate-400">
            First 120 spans shown
          </span>
        </div>
        <div className="overflow-x-auto max-h-[340px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-slate-950 text-slate-400 sticky top-0">
              <tr className="border-b border-slate-800">
                <th className="py-2.5 px-4 font-semibold">#</th>
                <th className="py-2.5 px-4 font-semibold">Start</th>
                <th className="py-2.5 px-4 font-semibold">End</th>
                <th className="py-2.5 px-4 font-semibold text-right">Duration</th>
                <th className="py-2.5 px-4 font-semibold text-right">Ticks</th>
                <th className="py-2.5 px-4 font-semibold">Active Keys</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {selectedRun.spans.slice(0, 120).map((sp, i) => (
                <tr key={i} className="hover:bg-slate-800/40">
                  <td className="py-2 px-4 font-mono-tabular text-slate-500">{i + 1}</td>
                  <td className="py-2 px-4 font-mono-tabular text-slate-200">{formatTimeMs(sp.startMs)}</td>
                  <td className="py-2 px-4 font-mono-tabular text-slate-200">{formatTimeMs(sp.endMs)}</td>
                  <td className="py-2 px-4 font-mono-tabular text-slate-300 text-right">
                    {Math.round(sp.endMs - sp.startMs)} ms
                  </td>
                  <td className="py-2 px-4 font-mono-tabular text-slate-400 text-right">
                    {sp.startTick}–{sp.endTick}
                  </td>
                  <td className="py-2 px-4 font-mono-tabular font-bold text-amber-400">
                    {formatKeyMask(sp.mask)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
