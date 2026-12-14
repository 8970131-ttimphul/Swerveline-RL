import { useMemo, useState } from 'react';
import { Check, Copy, Download, ExternalLink } from 'lucide-react';
import { buildExtensionFiles, downloadExtensionZip } from '../rl/extensionBuilder';
import type { RecordedKeyRun } from '../rl/keyRecorder';
import { formatTimeMs } from '../rl/benchmarks';

interface ExtensionViewProps {
  runs: RecordedKeyRun[];
  selectedRunId: string | null;
  onSelectRun: (id: string) => void;
}

type CodeTab = 'contentJs' | 'manifestJson' | 'popupHtml' | 'popupJs' | 'bundledRunJson';

export function ExtensionView({
  runs,
  selectedRunId,
  onSelectRun,
}: ExtensionViewProps) {
  const [activeFile, setActiveFile] = useState<CodeTab>('contentJs');
  const [copied, setCopied] = useState(false);

  const selectedRun = useMemo(
    () => runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null,
    [runs, selectedRunId]
  );

  const files = useMemo(() => buildExtensionFiles(selectedRun), [selectedRun]);

  const fileTabs: Array<{ id: CodeTab; label: string }> = [
    { id: 'contentJs', label: 'content.js' },
    { id: 'manifestJson', label: 'manifest.json' },
    { id: 'popupHtml', label: 'popup.html' },
    { id: 'popupJs', label: 'popup.js' },
    { id: 'bundledRunJson', label: 'bundled_run.json' },
  ];

  const activeContent = files[activeFile];

  const handleCopyCode = async () => {
    await navigator.clipboard.writeText(activeContent);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Bundle Builder & Install Guide */}
      <div className="lg:col-span-5 space-y-5">
        <div className="border border-slate-800 rounded-xl bg-slate-900/60 p-5 space-y-4">
          <div>
            <h2 className="font-display text-xl font-bold text-slate-100">
              Chrome Extension for Swerveline
            </h2>
            <p className="mt-1 text-xs text-slate-400 leading-relaxed">
              Packages a ready-to-load Manifest V3 Chrome extension targeting{' '}
              <span className="font-mono-tabular text-slate-200">swervle-fake2.vercel.app</span>{' '}
              with closed-loop HUD timer synchronization and 60Hz key injection.
            </p>
          </div>

          <div>
            <label htmlFor="ext-run-select" className="block text-xs text-slate-400 mb-1.5">
              Pre-bundle Recorded Key Run
            </label>
            <select
              id="ext-run-select"
              value={selectedRun?.id ?? ''}
              onChange={(e) => onSelectRun(e.target.value)}
              disabled={runs.length === 0}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-xs font-mono-tabular text-slate-100"
            >
              {runs.length === 0 ? (
                <option value="">No recorded run yet (empty bundle)</option>
              ) : (
                runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.seed} · {formatTimeMs(r.timeMs)} · {r.spans.length} spans
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="flex flex-wrap gap-2.5">
            <button
              type="button"
              data-testid="download-extension-zip"
              onClick={() => downloadExtensionZip(selectedRun)}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-sm transition-colors whitespace-nowrap"
            >
              <Download className="w-4 h-4" aria-hidden="true" />
              <span>Download Extension (.zip)</span>
            </button>

            <a
              href="https://swervle-fake2.vercel.app/"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-slate-200 whitespace-nowrap"
            >
              <span>Open Real Game</span>
              <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
            </a>
          </div>
        </div>

        <div className="border border-slate-800 rounded-xl bg-slate-900/50 p-5 space-y-3">
          <h3 className="font-display text-base font-bold text-slate-100">
            Installation & Live Playback Steps
          </h3>
          <ol className="space-y-2.5 text-xs text-slate-300 leading-relaxed list-decimal list-inside">
            <li>
              Download and unzip <span className="font-mono-tabular text-slate-100">swerveline-rl-extension.zip</span> into a folder on your computer.
            </li>
            <li>
              Open Chrome and visit <span className="font-mono-tabular text-amber-400">chrome://extensions</span>, then enable <strong className="text-slate-100">Developer mode</strong> in the top-right corner.
            </li>
            <li>
              Click <strong className="text-slate-100">Load unpacked</strong> and select the unzipped extension folder.
            </li>
            <li>
              Open <span className="font-mono-tabular text-cyan-400">swervle-fake2.vercel.app</span>. Use the bottom-left <strong className="text-slate-100">Swerveline RL Driver</strong> dock to click <strong className="text-slate-100">Sync Seed</strong> and press <strong className="text-slate-100">Arm Auto-Race [F9]</strong>.
            </li>
          </ol>
          <p className="text-[11px] text-slate-400 pt-1 border-t border-slate-800">
            Tip: You can paste newly exported JSON runs directly into the extension popup without reinstalling the unpacked folder.
          </p>
        </div>
      </div>

      {/* Right: Inspectable Source Code */}
      <div className="lg:col-span-7 border border-slate-800 rounded-xl bg-slate-900/50 overflow-hidden">
        <div className="px-4 py-2.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-slate-950/70">
          <div className="flex items-center gap-1 overflow-x-auto">
            {fileTabs.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveFile(t.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-mono-tabular transition-colors whitespace-nowrap shrink-0 ${
                  activeFile === t.id
                    ? 'bg-slate-800 text-amber-400 font-bold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleCopyCode}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 whitespace-nowrap shrink-0"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" /> : <Copy className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />}
            <span>{copied ? 'Copied' : 'Copy File'}</span>
          </button>
        </div>

        <pre className="p-4 text-[11px] leading-relaxed font-mono-tabular text-slate-300 overflow-x-auto max-h-[540px] overflow-y-auto bg-slate-950">
          <code>{activeContent}</code>
        </pre>
      </div>
    </div>
  );
}
