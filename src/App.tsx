import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  Pause,
  Play,
  RotateCcw,
  Shuffle,
  StepForward,
  Video,
} from 'lucide-react';
import { generateRandomSeed, getDailySeed } from './sim/prng';
import { generateTrack } from './sim/trackGen';
import type { GhostRecording, MapMode, TrackData } from './sim/types';
import {
  createInitialWeights,
  PARAM_COUNT,
  type GenerationStats,
  type PolicyMode,
  type RLModelId,
  type TrainingAttempt,
} from './rl/policy';
import { ParallelTrainerPool } from './rl/trainerPool';
import type { RecordedKeyRun } from './rl/keyRecorder';
import {
  formatTimeMs,
  getPresetBenchmarks,
  loadStoredRecords,
  mergeLiveWorldRecords,
  saveStoredRecords,
  type HumanBenchmark,
} from './rl/benchmarks';
import {
  aggregateTrackWorldRecords,
  fetchLiveGhostRecording,
  fetchLiveLeaderboardRuns,
  loadCachedLiveRuns,
  type LiveLeaderboardRun,
} from './rl/leaderboardSync';
import { downloadExtensionZip } from './rl/extensionBuilder';
import { TrackViewport, type ViewportMode } from './components/TrackViewport';
import { RewardChart } from './components/RewardChart';
import { AttemptBrowser } from './components/AttemptBrowser';
import { KeyRecorderView } from './components/KeyRecorderView';
import { RecordsView, type LiveSyncStatus } from './components/RecordsView';
import { ExtensionView } from './components/ExtensionView';

type AppTab = 'lab' | 'recorder' | 'records' | 'extension';

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('lab');
  const [seed, setSeed] = useState<string>(() => getDailySeed());
  const [seedMode, setSeedMode] = useState<MapMode>('daily');
  const [seedInput, setSeedInput] = useState<string>(() => getDailySeed());
  const [modelId, setModelId] = useState<RLModelId>('ttimphul-v1.1');
  const [policyMode, setPolicyMode] = useState<PolicyMode>('standard');
  const [pairsPerGen, setPairsPerGen] = useState<number>(12);

  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [generation, setGeneration] = useState<number>(0);
  const [bestTimeMs, setBestTimeMs] = useState<number | null>(null);
  const [bestProgress, setBestProgress] = useState<number>(0);
  const [bestSpeed, setBestSpeed] = useState<number>(0);
  const [history, setHistory] = useState<GenerationStats[]>([]);
  const [attempts, setAttempts] = useState<TrainingAttempt[]>([]);
  const [branchIndex, setBranchIndex] = useState<number>(1);
  const [previewAttemptId, setPreviewAttemptId] = useState<string | null>(null);
  const [bestTrajectory, setBestTrajectory] = useState<
    Array<{ x: number; y: number; z: number; yaw: number; frenzyMode: boolean }> | undefined
  >(undefined);
  const [weights, setWeights] = useState<Float32Array>(() =>
    createInitialWeights(202612, 'standard', 'ttimphul-v1.1')
  );

  const [viewportMode, setViewportMode] = useState<ViewportMode>('watch-ai');
  const [liveRuns, setLiveRuns] = useState<LiveLeaderboardRun[]>(() =>
    loadCachedLiveRuns()
  );
  const [liveSyncStatus, setLiveSyncStatus] = useState<LiveSyncStatus>('loading');
  const [liveSyncError, setLiveSyncError] = useState<string | null>(null);
  const [activeHumanGhost, setActiveHumanGhost] = useState<GhostRecording | null>(null);

  const [recordsState, setRecordsState] = useState(() => {
    const initial = loadStoredRecords();
    const cachedLive = loadCachedLiveRuns();
    if (cachedLive.length === 0) return initial;
    return {
      ...initial,
      benchmarks: mergeLiveWorldRecords(
        initial.benchmarks,
        aggregateTrackWorldRecords(cachedLive)
      ),
    };
  });
  const [selectedRunId, setSelectedRunId] = useState<string | null>(
    () => loadStoredRecords().aiRuns[0]?.id ?? null
  );
  const [lastRecordedBanner, setLastRecordedBanner] = useState<string | null>(null);

  const poolRef = useRef<ParallelTrainerPool | null>(null);

  const track: TrackData = useMemo(
    () => generateTrack(seed, seedMode),
    [seed, seedMode]
  );

  const presets = useMemo(() => getPresetBenchmarks(), []);

  const liveBySeed = useMemo(
    () => aggregateTrackWorldRecords(liveRuns),
    [liveRuns]
  );

  const currentBenchmark: HumanBenchmark = useMemo(() => {
    const existing = recordsState.benchmarks[track.seed];
    if (existing) return existing;
    return {
      seed: track.seed,
      label: 'Custom Track',
      biome: track.biome,
      driverName: 'Default Target',
      humanTimeMs: 28000,
      source: 'preset',
      updatedAt: new Date().toISOString(),
    };
  }, [recordsState.benchmarks, track.seed, track.biome]);

  const activeRunForExtension = useMemo(() => {
    const byId = recordsState.aiRuns.find((r) => r.id === selectedRunId);
    if (byId) return byId;
    const forSeed = recordsState.aiRuns.find((r) => r.seed === track.seed);
    return forSeed ?? recordsState.aiRuns[0] ?? null;
  }, [recordsState.aiRuns, selectedRunId, track.seed]);

  const refreshLiveLeaderboard = useCallback(async () => {
    setLiveSyncStatus('loading');
    setLiveSyncError(null);
    try {
      const runs = await fetchLiveLeaderboardRuns(500);
      setLiveRuns(runs);
      const aggregated = aggregateTrackWorldRecords(runs);
      setRecordsState((prev) => ({
        ...prev,
        benchmarks: mergeLiveWorldRecords(prev.benchmarks, aggregated),
      }));
      setLiveSyncStatus('synced');
    } catch (err) {
      setLiveSyncStatus('error');
      setLiveSyncError(
        err instanceof Error ? err.message : 'Unable to reach live leaderboard'
      );
    }
  }, []);

  useEffect(() => {
    void refreshLiveLeaderboard();
  }, [refreshLiveLeaderboard]);

  // Fetch WR ghost poses whenever active track seed or live WR changes
  useEffect(() => {
    const wrRun = liveBySeed[track.seed];
    if (!wrRun) {
      setActiveHumanGhost(null);
      return;
    }
    let cancelled = false;
    fetchLiveGhostRecording(wrRun).then((ghost) => {
      if (!cancelled) {
        setActiveHumanGhost(ghost);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [track.seed, liveBySeed]);

  // Persist records whenever benchmarks or runs update
  useEffect(() => {
    saveStoredRecords(recordsState);
  }, [recordsState]);

  // Initialize parallel multi-worker RL training pool
  useEffect(() => {
    const pool = new ParallelTrainerPool(
      (msg) => {
        setGeneration(msg.generation);
        setBestTimeMs(msg.bestTimeMs);
        setBestProgress(msg.bestProgress);
        setBestSpeed(msg.bestSpeed);
        setIsTraining(msg.running);
        setAttempts(msg.attempts);
        setBranchIndex(msg.branchIndex);
        if (msg.bestTheta && msg.bestTheta.length === PARAM_COUNT) {
          setWeights(msg.bestTheta);
        }
        if (msg.trajectory) {
          setBestTrajectory(msg.trajectory);
        }
        if (msg.stats) {
          setHistory((prev) => [...prev, msg.stats!]);
        }
      },
      (run) => {
        setRecordsState((prev) => ({
          ...prev,
          aiRuns: [run, ...prev.aiRuns].slice(0, 40),
        }));
        setSelectedRunId(run.id);
        setLastRecordedBanner(
          `Recorded ${run.totalTicks} ticks (${run.spans.length} spans) · ${formatTimeMs(run.timeMs)}`
        );
      }
    );
    poolRef.current = pool;

    return () => {
      pool.dispose();
      poolRef.current = null;
    };
  }, []);

  // Re-initialize trainer pool whenever track seed, policyMode, or modelId changes
  useEffect(() => {
    setIsTraining(false);
    setGeneration(0);
    setBestTimeMs(null);
    setBestProgress(0);
    setBestSpeed(0);
    setHistory([]);
    setAttempts([]);
    setBranchIndex(1);
    setPreviewAttemptId(null);
    setBestTrajectory(undefined);
    setLastRecordedBanner(null);

    const matchingGhost =
      activeHumanGhost && activeHumanGhost.seed === track.seed ? activeHumanGhost : null;
    poolRef.current?.init(track.seed, track.mode, policyMode, modelId, 202612, matchingGhost);
  }, [track.seed, track.mode, policyMode, modelId]);

  // Synchronize asynchronously loaded WR ghost into shadow-v.1.0 pool trainer & workers
  useEffect(() => {
    if (modelId !== 'shadow-v.1.0') return;
    const matchingGhost =
      activeHumanGhost && activeHumanGhost.seed === track.seed ? activeHumanGhost : null;
    poolRef.current?.setShadowGhost(matchingGhost);
  }, [activeHumanGhost, modelId, track.seed]);

  const handleToggleTrain = () => {
    if (!poolRef.current) return;
    if (isTraining) {
      poolRef.current.pause();
      setIsTraining(false);
    } else {
      poolRef.current.start(pairsPerGen);
      setIsTraining(true);
    }
  };

  const handleStepOnce = () => {
    if (!poolRef.current || isTraining) return;
    void poolRef.current.stepOnce(pairsPerGen);
  };

  const handleResetTrainer = () => {
    const freshSeed = 202612 + Math.floor(Math.random() * 1000);
    setIsTraining(false);
    setGeneration(0);
    setBestTimeMs(null);
    setBestProgress(0);
    setBestSpeed(0);
    setHistory([]);
    setAttempts([]);
    setBranchIndex(1);
    setPreviewAttemptId(null);
    setBestTrajectory(undefined);
    setLastRecordedBanner(null);
    setWeights(createInitialWeights(freshSeed, policyMode, modelId));
    const matchingGhost =
      activeHumanGhost && activeHumanGhost.seed === track.seed ? activeHumanGhost : null;
    poolRef.current?.init(track.seed, track.mode, policyMode, modelId, freshSeed, matchingGhost);
  };

  const handleRecordKeys = () => {
    poolRef.current?.record();
  };

  const handlePreviewAttempt = (attemptId: string | null) => {
    setPreviewAttemptId(attemptId);
    if (attemptId !== null) {
      setViewportMode('watch-ai');
    }
  };

  const handleRecordAttempt = (attempt: TrainingAttempt) => {
    poolRef.current?.recordTheta(attempt.theta, attempt.generation);
  };

  const previewAttempt = useMemo(
    () => (previewAttemptId ? attempts.find((a) => a.id === previewAttemptId) ?? null : null),
    [attempts, previewAttemptId]
  );

  const viewportWeights = previewAttempt ? previewAttempt.theta : weights;
  const viewportTrajectory = previewAttempt ? previewAttempt.trajectory : bestTrajectory;

  const handleApplySeed = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = seedInput.trim();
    if (!cleaned) return;
    setSeed(cleaned);
    setSeedMode('seeded');
  };

  const handleRandomSeed = () => {
    const next = generateRandomSeed();
    setSeed(next);
    setSeedInput(next);
    setSeedMode('random');
  };

  const handleDailySeed = () => {
    const next = getDailySeed();
    setSeed(next);
    setSeedInput(next);
    setSeedMode('daily');
  };

  const handleManualFinish = useCallback((run: RecordedKeyRun) => {
    setRecordsState((prev) => {
      const existing = prev.benchmarks[run.seed];
      const shouldUpdateTarget = !existing || run.timeMs < existing.humanTimeMs;
      const nextBenchmarks = shouldUpdateTarget
        ? {
            ...prev.benchmarks,
            [run.seed]: {
              seed: run.seed,
              label: existing?.label ?? 'Manual Run',
              biome: run.biome,
              driverName: 'You (Manual)',
              humanTimeMs: run.timeMs,
              source: 'manual' as const,
              updatedAt: new Date().toISOString(),
            },
          }
        : prev.benchmarks;

      return {
        benchmarks: nextBenchmarks,
        aiRuns: [run, ...prev.aiRuns].slice(0, 40),
      };
    });
    setSelectedRunId(run.id);
  }, []);

  const deltaVsHuman =
    bestTimeMs !== null ? bestTimeMs - currentBenchmark.humanTimeMs : null;
  const recordBeaten = deltaVsHuman !== null && deltaVsHuman < 0;

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      {/* Top Bar Contract: Brand wordmark — 4 single-line nav links — 1 primary CTA */}
      <header className="border-b border-slate-800/90 bg-slate-950 px-4 sm:px-6 py-3">
        <div className="max-w-[1440px] mx-auto flex items-center justify-between gap-4 md:gap-8">
          <a
            href="#lab"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('lab');
            }}
            className="font-display text-lg font-bold tracking-tight text-slate-50 whitespace-nowrap shrink-0"
          >
            Swerveline RL
          </a>

          <nav className="hidden md:flex items-center gap-6" aria-label="Primary sections">
            {(
              [
                { id: 'lab', label: 'Training Lab' },
                { id: 'recorder', label: 'Key Recorder' },
                { id: 'records', label: 'Records' },
                { id: 'extension', label: 'Chrome Extension' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`py-1 text-sm font-medium border-b-2 whitespace-nowrap shrink-0 ${
                  activeTab === tab.id
                    ? 'border-amber-500 text-slate-50'
                    : 'border-transparent text-slate-400 hover:text-slate-100'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => downloadExtensionZip(activeRunForExtension)}
              className="inline-flex items-center gap-2 px-3 sm:px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-bold whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download Extension</span>
            </button>
          </div>
        </div>

        {/* Mobile section tabs */}
        <nav className="md:hidden mt-2.5 pt-2 border-t border-slate-800/80 flex items-center gap-4 overflow-x-auto" aria-label="Mobile sections">
          {(
            [
              { id: 'lab', label: 'Training Lab' },
              { id: 'recorder', label: 'Key Recorder' },
              { id: 'records', label: 'Records' },
              { id: 'extension', label: 'Extension' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`py-1 text-xs font-medium border-b-2 whitespace-nowrap shrink-0 ${
                activeTab === tab.id
                  ? 'border-amber-500 text-slate-50'
                  : 'border-transparent text-slate-400 hover:text-slate-100'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-4 sm:py-6">
        {activeTab === 'lab' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left Dominant Anchor: 3D Track & Live Simulation */}
            <div className="lg:col-span-8 space-y-4">
              <TrackViewport
                track={track}
                weights={viewportWeights}
                policyMode={policyMode}
                modelId={previewAttempt?.modelId ?? modelId}
                previewKey={previewAttempt?.id ?? null}
                viewportMode={viewportMode}
                replayRun={activeRunForExtension}
                humanGhost={activeHumanGhost}
                bestTrajectory={viewportTrajectory}
                onChangeViewportMode={setViewportMode}
                onManualFinish={handleManualFinish}
              />

              {/* Track Presets & Seed Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 rounded-xl border border-slate-800 bg-slate-900/50">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={handleDailySeed}
                    className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                      track.seed === getDailySeed()
                        ? 'bg-slate-800 text-amber-400'
                        : 'text-slate-300 hover:bg-slate-800/70'
                    }`}
                  >
                    Daily Map
                  </button>
                  {presets.slice(1).map((p) => (
                    <button
                      key={p.seed}
                      type="button"
                      onClick={() => {
                        setSeed(p.seed);
                        setSeedInput(p.seed);
                        setSeedMode('seeded');
                      }}
                      className={`px-2.5 py-1.5 rounded-md text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                        track.seed === p.seed
                          ? 'bg-slate-800 text-amber-400'
                          : 'text-slate-300 hover:bg-slate-800/70'
                      }`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>

                <form onSubmit={handleApplySeed} className="flex items-center gap-2">
                  <input
                    type="text"
                    aria-label="Track seed"
                    value={seedInput}
                    onChange={(e) => setSeedInput(e.target.value)}
                    placeholder="Enter track seed..."
                    className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs font-mono-tabular text-slate-100 w-40"
                  />
                  <button
                    type="submit"
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-100 whitespace-nowrap shrink-0"
                  >
                    Load Seed
                  </button>
                  <button
                    type="button"
                    onClick={handleRandomSeed}
                    aria-label="Generate random seed"
                    className="p-1.5 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-700 text-slate-300"
                  >
                    <Shuffle className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </form>
              </div>

              <AttemptBrowser
                attempts={attempts}
                modelId={modelId}
                branchIndex={branchIndex}
                previewAttemptId={previewAttempt?.id ?? null}
                onPreviewAttempt={handlePreviewAttempt}
                onRecordAttempt={handleRecordAttempt}
              />
            </div>

            {/* Right Control Column: Offline RL Trainer & Telemetry */}
            <div className="lg:col-span-4 border border-slate-800 rounded-xl bg-slate-900/50 p-5 space-y-5">
              {/* Target Benchmark Header */}
              <div className="pb-4 border-b border-slate-800">
                <div className="flex items-baseline justify-between gap-2">
                  <h1 className="font-display text-lg font-bold text-slate-50">
                    Offline RL Trainer
                  </h1>
                  <button
                    type="button"
                    onClick={() => setActiveTab('records')}
                    className="text-xs text-slate-400 hover:text-amber-400 underline underline-offset-4 whitespace-nowrap shrink-0"
                  >
                    Edit Target
                  </button>
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                  <span>{currentBenchmark.driverName}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono-tabular text-emerald-400 font-semibold">
                    {formatTimeMs(currentBenchmark.humanTimeMs)}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span
                    data-testid="target-source-label"
                    className={
                      currentBenchmark.source === 'live'
                        ? 'text-emerald-400'
                        : 'text-slate-400'
                    }
                  >
                    {currentBenchmark.source === 'live'
                      ? 'Live WR'
                      : currentBenchmark.source === 'manual'
                        ? 'Manual PB'
                        : currentBenchmark.source === 'custom'
                          ? 'Custom'
                          : 'Est. Baseline'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono-tabular">{Math.round(track.totalLength)}m</span>
                </div>
              </div>

              {/* RL Model & Policy Mode */}
              <div className="space-y-3">
                <div>
                  <span className="block text-xs font-medium text-slate-400 mb-1.5">
                    RL Model
                  </span>
                  <div className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-slate-950 border border-slate-800">
                    <button
                      type="button"
                      data-testid="model-v10-btn"
                      onClick={() => setModelId('ttimphul-v1.0')}
                      className={`py-1.5 px-2 rounded text-xs font-semibold font-mono-tabular transition-colors whitespace-nowrap ${
                        modelId === 'ttimphul-v1.0'
                          ? 'bg-slate-800 text-amber-400'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      ttimphul-v1.0
                    </button>
                    <button
                      type="button"
                      data-testid="model-v11-btn"
                      onClick={() => setModelId('ttimphul-v1.1')}
                      className={`py-1.5 px-2 rounded text-xs font-semibold font-mono-tabular transition-colors whitespace-nowrap ${
                        modelId === 'ttimphul-v1.1'
                          ? 'bg-slate-800 text-emerald-400'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      ttimphul-v1.1
                    </button>
                    <button
                      type="button"
                      data-testid="model-shadow-btn"
                      onClick={() => setModelId('shadow-v.1.0')}
                      className={`py-1.5 px-2 rounded text-xs font-semibold font-mono-tabular transition-colors whitespace-nowrap ${
                        modelId === 'shadow-v.1.0'
                          ? 'bg-slate-800 text-indigo-400'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      shadow-v.1.0
                    </button>
                  </div>
                </div>

                <div>
                  <span className="block text-xs font-medium text-slate-400 mb-1.5">
                    RL Policy Objective
                  </span>
                  <div className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-slate-950 border border-slate-800">
                    <button
                      type="button"
                      onClick={() => setPolicyMode('standard')}
                      className={`py-1.5 px-2 rounded text-xs font-semibold transition-colors whitespace-nowrap ${
                        policyMode === 'standard'
                          ? 'bg-slate-800 text-amber-400'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Open-Line Forward
                    </button>
                    <button
                      type="button"
                      onClick={() => setPolicyMode('frenzy')}
                      className={`py-1.5 px-2 rounded text-xs font-semibold transition-colors whitespace-nowrap ${
                        policyMode === 'frenzy'
                          ? 'bg-slate-800 text-cyan-400'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Frenzy Reverse
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-3">
                  <label htmlFor="batch-size" className="text-xs font-medium text-slate-400">
                    Rollouts / Gen
                  </label>
                  <select
                    id="batch-size"
                    value={pairsPerGen}
                    onChange={(e) => setPairsPerGen(Number(e.target.value))}
                    className="px-2.5 py-1 rounded-md bg-slate-950 border border-slate-700 text-xs font-mono-tabular text-slate-200"
                  >
                    <option value={4}>8 rollouts (Extra Turbo)</option>
                    <option value={8}>16 rollouts (Turbo)</option>
                    <option value={12}>24 rollouts (Balanced)</option>
                    <option value={16}>32 rollouts (Deep)</option>
                  </select>
                </div>
              </div>

              {/* Primary Training Controls */}
              <div className="space-y-2.5">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    data-testid="train-toggle-btn"
                    onClick={handleToggleTrain}
                    className={`flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg font-bold text-sm transition-colors whitespace-nowrap ${
                      isTraining
                        ? 'bg-slate-800 hover:bg-slate-700 text-amber-400 border border-amber-500/40'
                        : 'bg-amber-500 hover:bg-amber-400 text-slate-950'
                    }`}
                  >
                    {isTraining ? (
                      <>
                        <Pause className="w-4 h-4" aria-hidden="true" />
                        <span>Pause Training</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-4 h-4 fill-current" aria-hidden="true" />
                        <span>Start Offline Training</span>
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={handleStepOnce}
                    disabled={isTraining}
                    aria-label="Step one generation"
                    title="Step 1 Generation"
                    className="p-2.5 rounded-lg bg-slate-950 hover:bg-slate-800 disabled:opacity-40 border border-slate-700 text-slate-200"
                  >
                    <StepForward className="w-4 h-4" aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    onClick={handleResetTrainer}
                    aria-label="Reset policy weights"
                    title="Reset Policy"
                    className="p-2.5 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-700 text-slate-200"
                  >
                    <RotateCcw className="w-4 h-4" aria-hidden="true" />
                  </button>
                </div>

                <button
                  type="button"
                  data-testid="record-keys-btn"
                  onClick={handleRecordKeys}
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-slate-950 hover:bg-slate-800 border border-cyan-500/40 text-cyan-300 font-semibold text-xs transition-colors whitespace-nowrap"
                >
                  <Video className="w-4 h-4" aria-hidden="true" />
                  <span>Record AI Key Run (60Hz)</span>
                </button>

                {lastRecordedBanner && (
                  <div
                    data-testid="recorded-run-banner"
                    className="px-3 py-2 rounded-lg bg-emerald-950/50 border border-emerald-500/40 text-xs text-emerald-200 flex items-center justify-between gap-2"
                  >
                    <span className="truncate">{lastRecordedBanner}</span>
                    <button
                      type="button"
                      onClick={() => setActiveTab('recorder')}
                      className="font-bold text-emerald-300 hover:underline whitespace-nowrap shrink-0"
                    >
                      Inspect
                    </button>
                  </div>
                )}
              </div>

              {/* Tabular 4-Metric Telemetry Grid */}
              <div className="grid grid-cols-2 gap-x-4 gap-y-3 pt-4 border-t border-slate-800">
                <div>
                  <div className="text-[11px] text-slate-400">Generation</div>
                  <div
                    className="font-mono-tabular text-lg font-bold text-slate-100"
                    data-testid="stat-generation"
                  >
                    {generation}
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-slate-400">Best AI Time</div>
                  <div
                    className={`font-mono-tabular text-lg font-bold ${
                      recordBeaten
                        ? 'text-emerald-400'
                        : bestTimeMs !== null
                          ? 'text-amber-400'
                          : 'text-slate-500'
                    }`}
                    data-testid="stat-best-time"
                  >
                    {formatTimeMs(bestTimeMs)}
                  </div>
                  {deltaVsHuman !== null && (
                    <div
                      className={`font-mono-tabular text-[11px] ${
                        recordBeaten ? 'text-emerald-400' : 'text-slate-400'
                      }`}
                    >
                      {recordBeaten
                        ? `${(deltaVsHuman / 1000).toFixed(3)}s vs Human`
                        : `+${(deltaVsHuman / 1000).toFixed(3)}s vs Human`}
                    </div>
                  )}
                </div>

                <div>
                  <div className="text-[11px] text-slate-400">Track Progress</div>
                  <div
                    className="font-mono-tabular text-base font-bold text-slate-200"
                    data-testid="stat-progress"
                  >
                    {(bestProgress * 100).toFixed(1)}%
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-slate-400">Peak Speed</div>
                  <div className="font-mono-tabular text-base font-bold text-slate-200">
                    {Math.round(bestSpeed)} u/s
                  </div>
                </div>
              </div>

              {/* RL Convergence Chart */}
              <RewardChart
                history={history}
                humanRecordMs={currentBenchmark.humanTimeMs}
              />
            </div>
          </div>
        )}

        {activeTab === 'recorder' && (
          <KeyRecorderView
            runs={recordsState.aiRuns}
            selectedRunId={selectedRunId}
            onSelectRun={setSelectedRunId}
            onWatchInLab={(run) => {
              setSeed(run.seed);
              setSeedInput(run.seed);
              setSeedMode(run.mode);
              setSelectedRunId(run.id);
              setViewportMode('replay-run');
              setActiveTab('lab');
            }}
            onGoToLab={() => setActiveTab('lab')}
          />
        )}

        {activeTab === 'records' && (
          <RecordsView
            benchmarks={recordsState.benchmarks}
            aiRuns={recordsState.aiRuns}
            liveRuns={liveRuns}
            liveSyncStatus={liveSyncStatus}
            liveSyncError={liveSyncError}
            activeSeed={track.seed}
            onRefreshLive={() => void refreshLiveLeaderboard()}
            onLoadSeedInLab={(nextSeed, nextMode) => {
              setSeed(nextSeed);
              setSeedInput(nextSeed);
              setSeedMode(
                nextMode ??
                  (nextSeed === getDailySeed() || nextSeed.startsWith('DAILY-')
                    ? 'daily'
                    : 'seeded')
              );
              setActiveTab('lab');
            }}
            onInspectRun={(run) => {
              setSelectedRunId(run.id);
              setActiveTab('recorder');
            }}
            onDeleteRun={(id) => {
              setRecordsState((prev) => ({
                ...prev,
                aiRuns: prev.aiRuns.filter((r) => r.id !== id),
              }));
            }}
            onUpdateHumanBenchmark={(targetSeed, timeMs, driverName) => {
              const targetTrack = generateTrack(targetSeed, 'seeded');
              setRecordsState((prev) => ({
                ...prev,
                benchmarks: {
                  ...prev.benchmarks,
                  [targetSeed]: {
                    seed: targetSeed,
                    label: prev.benchmarks[targetSeed]?.label ?? 'Custom Target',
                    biome: targetTrack.biome,
                    driverName,
                    humanTimeMs: timeMs,
                    source: 'custom',
                    updatedAt: new Date().toISOString(),
                  },
                },
              }));
            }}
          />
        )}

        {activeTab === 'extension' && (
          <ExtensionView
            runs={recordsState.aiRuns}
            selectedRunId={selectedRunId}
            onSelectRun={setSelectedRunId}
          />
        )}
      </main>
    </div>
  );
}
