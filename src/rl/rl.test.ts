import test from 'node:test';
import assert from 'node:assert/strict';
import { generateTrack } from '../sim/trackGen';
import { getDailySeed } from '../sim/prng';
import { createInitialVehicleState } from '../sim/physics';
import { extractObservation, OBS_DIM } from './observations';
import {
  buildShadowCorridor,
  createSteerSmoother,
  createTrainerState,
  evaluatePolicyRollout,
  logitsToControlInput,
  recordPolicyRun,
  recordThetaRun,
  stepTrainerGeneration,
  warmupShadowPolicyFromGhost,
} from './policy';
import { verifyRecordedKeyRun } from './keyRecorder';
import { buildExtensionFiles } from './extensionBuilder';
import { downsampleHistory } from './chartDownsample';
import {
  aggregateTrackWorldRecords,
  parseGhostRecordingDoc,
  parseLeaderboardRunDoc,
} from './leaderboardSync';
import { getPresetBenchmarks, mergeLiveWorldRecords } from './benchmarks';

test('observation extractor outputs finite 30-dim vector with surface, gear, and roll signals', () => {
  const dailyTrack = generateTrack(getDailySeed(new Date('2026-12-14T12:00:00Z')), 'daily');
  const canyonTrack = generateTrack('APEX-CANYON-101', 'seeded');
  const alpineTrack = generateTrack('FROST-PEAK-77', 'seeded');
  const alpineForce: typeof dailyTrack = { ...alpineTrack, biome: 'alpine' };
  const canyonForce: typeof canyonTrack = { ...canyonTrack, biome: 'canyon' };

  assert.equal(OBS_DIM, 30);
  const vehicle = createInitialVehicleState(dailyTrack);
  vehicle.gear = 5;
  vehicle.forwardSpeed = 50; // 5 u/s above GEAR_DOWNSHIFT_SPEEDS[5] (45)
  vehicle.roll = 0.46;
  vehicle.angularVelZ = 1.4;
  vehicle.pitch = -0.23;

  const buf = new Float32Array(OBS_DIM);
  const snap = extractObservation(vehicle, dailyTrack, buf, false, undefined, 0);
  assert.ok(snap !== null);
  assert.equal(snap.lookaheadPoints.length, 4);
  assert.ok(Number.isFinite(snap.nextGatePoint.dist) && snap.nextGatePoint.dist > 0);
  for (let i = 0; i < OBS_DIM; i++) {
    assert.ok(Number.isFinite(buf[i]), `obs[${i}] should be finite`);
  }

  assert.ok(buf[22] > 0 && buf[23] > 0, 'Near and far surface-ahead grip should be positive');
  assert.ok(Math.abs(buf[25] - 4 / 6) < 1e-4, `Expected gearNorm 4/6 for gear 5, got ${buf[25]}`);
  assert.ok(buf[26] > 0.3 && buf[26] < 0.5, `Expected positive downshift headroom, got ${buf[26]}`);
  assert.ok(buf[27] > 0.35 && buf[28] > 0.35 && buf[29] < -0.15, 'Roll, rollVel, pitch must map');

  const canyonBuf = new Float32Array(OBS_DIM);
  const alpineBuf = new Float32Array(OBS_DIM);
  extractObservation(createInitialVehicleState(canyonForce), canyonForce, canyonBuf, false, undefined, 0);
  extractObservation(createInitialVehicleState(alpineForce), alpineForce, alpineBuf, false, undefined, 0);
  assert.ok(canyonBuf[24] > alpineBuf[24], 'Dirt biome off-road grip must exceed alpine ice grip');
});

test('4-pillar Open-Line NES discovers upright fast off-road shortcuts and sustains high gears', () => {
  const track = generateTrack('DAILY-2026-12-14', 'daily');
  const trainer = createTrainerState('standard', 42);

  const initialRollout = evaluatePolicyRollout(trainer.bestTheta, track, 'standard', {
    maxTicks: 2400,
    earlyStop: true,
  });

  for (let g = 0; g < 55; g++) {
    stepTrainerGeneration(trainer, track, 12);
  }

  assert.ok(
    trainer.bestProgress > initialRollout.maxProgress,
    `Expected progress improvement (${trainer.bestProgress} > ${initialRollout.maxProgress})`
  );
  assert.ok(
    trainer.bestTimeMs !== null && trainer.bestTimeMs < 30000,
    `Expected 4-pillar Open-Line policy to finish Daily track under 30s, got ${trainer.bestTimeMs}`
  );

  const bestEval = evaluatePolicyRollout(trainer.bestTheta, track, 'standard', {
    maxTicks: 3200,
    earlyStop: false,
  });
  assert.equal(bestEval.finished, true);
  assert.equal(bestEval.tippedOver, false, 'Winning rollout should remain upright without flipping');
  assert.ok(bestEval.maxSpeed >= 52, `Expected Gear 5+ pace >= 52 u/s, got ${bestEval.maxSpeed}`);
  assert.ok(
    bestEval.offTrackTicks > 0,
    `Expected Open-Line policy to utilize off-road cutting (offTrackTicks=${bestEval.offTrackTicks})`
  );
});

test('rollout aborts immediately with strong penalty when car flips over', () => {
  const baseTrack = generateTrack('APEX-CANYON-101', 'seeded');
  // Create a copy with a steep lateral roll bank across early roadbed so full-throttle tips the chassis
  const tippedTrack = {
    ...baseTrack,
    samples: baseTrack.samples.map((s, idx) =>
      idx >= 6 && idx <= 45
        ? { ...s, nx: s.rx * 0.968, ny: 0.25, nz: s.rz * 0.968 }
        : s
    ),
  };
  const trainer = createTrainerState('standard', 7);
  // Force full throttle straight ahead (zero steer)
  trainer.bestTheta.fill(0);
  trainer.bestTheta[400] = 5.0; // throttle bias b2[0]

  const aborted = evaluatePolicyRollout(trainer.bestTheta, tippedTrack, 'standard', {
    maxTicks: 1200,
    earlyStop: true,
  });
  const unAborted = evaluatePolicyRollout(trainer.bestTheta, tippedTrack, 'standard', {
    maxTicks: 350,
    earlyStop: false,
  });

  assert.equal(aborted.tippedOver, true);
  assert.ok(aborted.totalTicks < 350, `Expected immediate abort (<350 ticks), got ${aborted.totalTicks}`);
  assert.ok(aborted.reward < -250, `Expected strong negative flip penalty, got ${aborted.reward}`);
  assert.equal(unAborted.totalTicks, 350);
});

test('key recorder produces deterministic replay with zero drift and builds MV3 extension', () => {
  const track = generateTrack('APEX-CANYON-101', 'seeded');
  const trainer = createTrainerState('standard', 42);
  for (let g = 0; g < 30; g++) {
    stepTrainerGeneration(trainer, track, 12);
  }
  const { run, rollout } = recordPolicyRun(trainer, track);
  assert.equal(rollout.finished, true);
  assert.ok(run.tickMasks.length > 100);
  assert.ok(run.spans.length > 0 && run.spans.length < run.tickMasks.length);

  const verification = verifyRecordedKeyRun(run, track);
  assert.equal(verification.finished, true);
  assert.equal(verification.matches, true);
  assert.ok(verification.driftMs <= 20, `Expected drift <= 20ms, got ${verification.driftMs}`);

  const ext = buildExtensionFiles(run);
  const manifest = JSON.parse(ext.manifestJson);
  assert.equal(manifest.manifest_version, 3);
  assert.ok(manifest.host_permissions.includes('https://swervle-fake2.vercel.app/*'));
  assert.ok(ext.contentJs.includes('KeyW'));
  assert.ok(ext.bundledRunJson.includes(run.seed));
});

test('downsampleHistory preserves Gen 1, latest Gen, extrema, and order over 1500 gens', () => {
  const full = Array.from({ length: 1500 }, (_, i) => ({
    generation: i + 1,
    meanReward: i === 420 ? -999 : i * 2,
    bestReward: i === 777 ? 9999 : i * 3 + 100,
    bestTimeMs: i >= 50 ? 29000 - i : null,
    bestProgress: Math.min(1, (i + 1) / 60),
    finishRate: i >= 50 ? 0.5 : 0,
    bestSpeed: 65,
    sigma: 0.14,
    improved: i % 5 === 0,
  }));

  const sampled = downsampleHistory(full, 180);
  assert.ok(sampled.length <= 270 && sampled.length >= 90);
  assert.equal(sampled[0].generation, 1);
  assert.equal(sampled[sampled.length - 1].generation, 1500);
  assert.ok(sampled.some((s) => s.generation === 421 && s.meanReward === -999));
  assert.ok(sampled.some((s) => s.generation === 778 && s.bestReward === 9999));

  for (let i = 1; i < sampled.length; i++) {
    assert.ok(sampled[i].generation > sampled[i - 1].generation);
  }
});

test('Firestore leaderboard & ghost REST parsers aggregate WRs and merge without clobbering custom targets', () => {
  const slowDoc = parseLeaderboardRunDoc({
    name: 'projects/p/databases/d/documents/raceTimes/run_slow',
    fields: {
      playerUid: { stringValue: 'u1' },
      playerName: { stringValue: 'Alex' },
      carColor: { stringValue: '#3B82F6' },
      seed: { stringValue: 'DAILY-2026-12-09' },
      mode: { stringValue: 'daily' },
      biome: { stringValue: 'canyon' },
      timeMs: { integerValue: '26400' },
      isPublic: { booleanValue: true },
      hasGhost: { booleanValue: true },
    },
  });
  const fastDoc = parseLeaderboardRunDoc({
    name: 'projects/p/databases/d/documents/raceTimes/run_fast',
    fields: {
      playerUid: { stringValue: 'u2' },
      playerName: { stringValue: 'Thimphu' },
      carColor: { stringValue: '#EF4444' },
      seed: { stringValue: 'DAILY-2026-12-09' },
      mode: { stringValue: 'daily' },
      biome: { stringValue: 'canyon' },
      timeMs: { integerValue: '23550' },
      isPublic: { booleanValue: true },
      hasGhost: { booleanValue: true },
    },
  });

  assert.ok(slowDoc && fastDoc);
  const wrMap = aggregateTrackWorldRecords([slowDoc, fastDoc]);
  assert.equal(wrMap['DAILY-2026-12-09'].id, 'run_fast');
  assert.equal(wrMap['DAILY-2026-12-09'].timeMs, 23550);

  const ghost = parseGhostRecordingDoc(
    {
      name: 'projects/p/databases/d/documents/raceGhosts/run_fast',
      fields: {
        runId: { stringValue: 'run_fast' },
        seed: { stringValue: 'DAILY-2026-12-09' },
        playerName: { stringValue: 'Thimphu' },
        carColor: { stringValue: '#EF4444' },
        timeMs: { integerValue: '23550' },
        frames: {
          arrayValue: {
            values: [
              {
                mapValue: {
                  fields: {
                    t: { doubleValue: 0.017 },
                    x: { doubleValue: -0.5 },
                    y: { doubleValue: 0.1 },
                    z: { doubleValue: 2.0 },
                    yaw: { doubleValue: 0.05 },
                    pitch: { integerValue: '0' },
                    roll: { integerValue: '0' },
                    steerAngle: { doubleValue: 0.01 },
                    frenzyMode: { booleanValue: false },
                  },
                },
              },
            ],
          },
        },
      },
    },
    fastDoc
  );
  assert.ok(ghost && ghost.frames.length === 1);
  assert.equal(ghost.label, 'Thimphu');
  assert.equal(ghost.timeMs, 23550);

  const initial: Record<string, ReturnType<typeof getPresetBenchmarks>[number]> = {
    'DAILY-2026-12-09': {
      seed: 'DAILY-2026-12-09',
      label: 'Daily Track',
      biome: 'canyon',
      driverName: 'Est. Baseline',
      humanTimeMs: 27400,
      source: 'preset',
      updatedAt: '2026-12-09T00:00:00Z',
    },
    'APEX-CANYON-101': {
      seed: 'APEX-CANYON-101',
      label: 'Custom Track',
      biome: 'canyon',
      driverName: 'Me',
      humanTimeMs: 21000,
      source: 'custom',
      updatedAt: '2026-12-09T00:00:00Z',
    },
  };
  const merged = mergeLiveWorldRecords(initial, {
    ...wrMap,
    'APEX-CANYON-101': { ...fastDoc, seed: 'APEX-CANYON-101', timeMs: 25000 },
  });
  assert.equal(merged['DAILY-2026-12-09'].source, 'live');
  assert.equal(merged['DAILY-2026-12-09'].driverName, 'Thimphu');
  assert.equal(merged['APEX-CANYON-101'].source, 'custom');
  assert.equal(merged['APEX-CANYON-101'].humanTimeMs, 21000);
});

test('zero-allocation outState ping-pong matches standard stepVehiclePhysics bit-for-bit', async () => {
  const { stepVehiclePhysics } = await import('../sim/physics');
  const { cloneBarriers } = await import('../sim/barriers');
  const track = generateTrack('DAILY-2026-12-14', 'daily');
  const cloned = cloneBarriers(track.barriers);

  let stdState = createInitialVehicleState(track);
  let fastCur = createInitialVehicleState(track);
  let fastBuf = createInitialVehicleState(track);

  for (let tick = 0; tick < 600; tick++) {
    const input = {
      throttle: true,
      reverse: false,
      left: tick % 90 > 45,
      right: tick % 90 <= 45 && tick % 30 > 10,
      handbrake: tick === 200,
    };
    stdState = stepVehiclePhysics(stdState, input, track, 1 / 60, undefined, cloned);
    const prev = fastCur;
    fastCur = stepVehiclePhysics(prev, input, track, 1 / 60, undefined, track.barriers, fastBuf);
    fastBuf = prev;
  }

  assert.equal(fastCur.x, stdState.x);
  assert.equal(fastCur.y, stdState.y);
  assert.equal(fastCur.z, stdState.z);
  assert.equal(fastCur.yaw, stdState.yaw);
  assert.equal(fastCur.forwardSpeed, stdState.forwardSpeed);
  assert.equal(fastCur.gear, stdState.gear);
  assert.equal(fastCur.tippedOver, stdState.tippedOver);
});

test('ttimphul-v1.1 uses exact same observation and initial weights as ttimphul-v1.0', () => {
  const track = generateTrack('DAILY-2026-12-14', 'daily');
  const vehicle = createInitialVehicleState(track);
  vehicle.x += 5;
  vehicle.yaw += 0.25;

  const v10Buf = new Float32Array(OBS_DIM);
  const v11Buf = new Float32Array(OBS_DIM);
  const v10Snap = extractObservation(vehicle, track, v10Buf, false, undefined, 0, false, 'ttimphul-v1.0');
  const v11Snap = extractObservation(vehicle, track, v11Buf, false, undefined, 0, false, 'ttimphul-v1.1');

  assert.deepEqual(Array.from(v11Buf), Array.from(v10Buf), 'v1.1 observation vector must match v1.0 exactly');
  assert.deepEqual(v11Snap, v10Snap, 'v1.1 sensor snapshot must match v1.0 exactly');

  const t10 = createTrainerState('standard', 77, 'ttimphul-v1.0');
  const t11 = createTrainerState('standard', 77, 'ttimphul-v1.1');
  assert.deepEqual(Array.from(t11.theta), Array.from(t10.theta), 'v1.1 initial weights must match v1.0 exactly');
});

test('ttimphul-v1.1 steering deadband and jitter filter eliminates alternating oscillation', () => {
  const smoother = createSteerSmoother();
  const logits = new Float32Array([0.9, 0, -0.5, -0.5]);

  // Simulate rapid alternating steering logit jitter (+0.20 / -0.20 every tick)
  let rawSwitches = 0;
  let smoothSwitches = 0;
  let prevRaw = 0;
  let prevSmooth = 0;
  for (let i = 0; i < 40; i++) {
    logits[1] = i % 2 === 0 ? 0.2 : -0.2;
    const rawIn = logitsToControlInput(logits);
    const rawDir = (rawIn.right ? 1 : 0) - (rawIn.left ? 1 : 0);
    if (i > 0 && rawDir !== prevRaw) rawSwitches++;
    prevRaw = rawDir;

    const smoothIn = logitsToControlInput(logits, smoother);
    const smoothDir = (smoothIn.right ? 1 : 0) - (smoothIn.left ? 1 : 0);
    if (i > 0 && smoothDir !== prevSmooth) smoothSwitches++;
    prevSmooth = smoothDir;
  }

  assert.ok(rawSwitches >= 30, `Expected high raw jitter switches, got ${rawSwitches}`);
  assert.equal(smoothSwitches, 0, 'Wider deadband + spike filter should eliminate left-right zig-zag');

  // Also verify immediate release when turn signal settles back inside deadband (no hold overshoot)
  logits[1] = 0.65;
  assert.equal(logitsToControlInput(logits, smoother).right, true);
  logits[1] = 0.0;
  logitsToControlInput(logits, smoother);
  assert.equal(logitsToControlInput(logits, smoother).right, false, 'Should release cleanly without multi-tick overshoot lock');
});

test('ttimphul-v1.1 trains with 8 rollouts (4 pairs Extra Turbo) and preserves deterministic key replay parity', () => {
  const track = generateTrack('DAILY-2026-12-14', 'daily');
  const trainer = createTrainerState('standard', 77, 'ttimphul-v1.1');

  for (let g = 0; g < 16; g++) {
    stepTrainerGeneration(trainer, track, 4);
  }

  assert.equal(trainer.modelId, 'ttimphul-v1.1');
  assert.ok(trainer.bestProgress >= 0.35, `Expected v1.1 progress >= 0.35 with 8 rollouts, got ${trainer.bestProgress}`);

  const { run, rollout } = recordThetaRun(
    trainer.bestTheta,
    track,
    'standard',
    trainer.generation,
    'ttimphul-v1.1'
  );
  assert.equal(rollout.timeMs, run.timeMs);
  const check = verifyRecordedKeyRun(run, track);
  assert.equal(check.checkpointsPassed, rollout.checkpointsPassed);
  assert.ok(check.driftMs <= 20);
});

test('shadow-v.1.0 builds WR corridor, runs MLP imitation warmup, and steps Extra Turbo batches', () => {
  const track = generateTrack('DAILY-2026-12-14', 'daily');
  const expertTrainer = createTrainerState('standard', 77, 'ttimphul-v1.0');
  for (let g = 0; g < 12; g++) {
    stepTrainerGeneration(expertTrainer, track, 4);
  }
  const { rollout: refRollout } = recordPolicyRun(expertTrainer, track);
  const refFrames = (refRollout.trajectory ?? []).map((p, idx) => ({
    t: idx * 0.05,
    x: p.x,
    y: p.y,
    z: p.z,
    yaw: p.yaw,
    steerAngle: 0,
    frenzyMode: p.frenzyMode,
  }));

  const shadowTrainer = createTrainerState('standard', 42, 'shadow-v.1.0');
  warmupShadowPolicyFromGhost(shadowTrainer, track, { frames: refFrames });

  assert.equal(shadowTrainer.modelId, 'shadow-v.1.0');
  assert.ok(shadowTrainer.shadowCorridor && shadowTrainer.shadowCorridor.length >= 2, 'Shadow corridor should be populated');
  assert.equal(
    buildShadowCorridor({ frames: refFrames }).length,
    shadowTrainer.shadowCorridor.length
  );
  assert.ok(shadowTrainer.bestProgress > 0.15, `Expected warmed shadow progress > 0.15, got ${shadowTrainer.bestProgress}`);

  const stepRes = stepTrainerGeneration(shadowTrainer, track, 4);
  assert.equal(stepRes.stats.generation, 1);
  assert.ok(Number.isFinite(stepRes.stats.bestReward));
});
