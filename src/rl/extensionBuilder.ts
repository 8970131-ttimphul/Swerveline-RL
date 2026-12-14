import JSZip from 'jszip';
import type { RecordedKeyRun } from './keyRecorder';

export interface ExtensionFiles {
  manifestJson: string;
  contentJs: string;
  overlayCss: string;
  popupHtml: string;
  popupJs: string;
  bundledRunJson: string;
  readmeTxt: string;
}

export function buildExtensionFiles(run: RecordedKeyRun | null): ExtensionFiles {
  const compactRun = run
    ? {
        id: run.id,
        seed: run.seed,
        mode: run.mode,
        biome: run.biome,
        policyMode: run.policyMode,
        generation: run.generation,
        timeMs: run.timeMs,
        checkpointsMs: run.checkpointsMs,
        maxSpeed: run.maxSpeed,
        usedFrenzy: run.usedFrenzy,
        totalTicks: run.totalTicks,
        fixedDt: run.fixedDt,
        tickMasks: run.tickMasks,
        spans: run.spans,
        createdAt: run.createdAt,
      }
    : null;

  const manifestJson = JSON.stringify(
    {
      manifest_version: 3,
      name: 'Swerveline RL Driver',
      version: '1.0.0',
      description:
        'Plays back recorded offline reinforcement learning key inputs directly on swervle-fake2.vercel.app.',
      permissions: ['storage', 'activeTab'],
      host_permissions: [
        'https://swervle-fake2.vercel.app/*',
        'http://localhost:3000/*',
      ],
      action: {
        default_popup: 'popup.html',
        default_title: 'Swerveline RL Driver',
      },
      content_scripts: [
        {
          matches: [
            'https://swervle-fake2.vercel.app/*',
            'http://localhost:3000/*',
          ],
          js: ['content.js'],
          css: ['overlay.css'],
          run_at: 'document_idle',
        },
      ],
      icons: {
        '48': 'icon48.png',
        '128': 'icon128.png',
      },
    },
    null,
    2
  );

  const bundledRunJson = JSON.stringify(compactRun, null, 2);

  const overlayCss = `#swervle-rl-dock {
  position: fixed;
  bottom: 16px;
  left: 16px;
  z-index: 999999;
  width: 310px;
  background: rgba(11, 17, 32, 0.94);
  border: 1px solid rgba(245, 158, 11, 0.45);
  border-radius: 10px;
  padding: 12px 14px;
  color: #f1f5f9;
  font-family: "Plus Jakarta Sans", system-ui, -apple-system, sans-serif;
  font-size: 12px;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
  pointer-events: auto;
}
#swervle-rl-dock * {
  box-sizing: border-box;
}
.srl-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}
.srl-title {
  font-weight: 700;
  font-size: 13px;
  color: #f59e0b;
  letter-spacing: 0.02em;
}
.srl-meta {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
  color: #cbd5e1;
  margin-bottom: 10px;
  line-height: 1.4;
}
.srl-keys {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 5px;
  margin-bottom: 10px;
}
.srl-key {
  text-align: center;
  padding: 5px 0;
  border-radius: 5px;
  background: #1e293b;
  border: 1px solid #334155;
  font-family: ui-monospace, monospace;
  font-size: 11px;
  font-weight: 700;
  color: #64748b;
}
.srl-key.active {
  background: #f59e0b;
  border-color: #fbbf24;
  color: #020617;
}
.srl-actions {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.srl-btn {
  border: none;
  border-radius: 6px;
  padding: 7px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.srl-btn-primary {
  background: #f59e0b;
  color: #020617;
}
.srl-btn-primary:hover {
  background: #fbbf24;
}
.srl-btn-secondary {
  background: #1e293b;
  color: #e2e8f0;
  border: 1px solid #334155;
}
.srl-btn-secondary:hover {
  background: #334155;
}
.srl-status {
  margin-top: 8px;
  font-size: 11px;
  color: #94a3b8;
  font-family: ui-monospace, monospace;
}
`;

  const contentJs = `(() => {
  const BUNDLED_RUN = ${JSON.stringify(compactRun)};

  const KEY_DEFS = [
    { bit: 1, code: 'KeyW', key: 'w', keyCode: 87, label: 'W' },
    { bit: 2, code: 'KeyS', key: 's', keyCode: 83, label: 'S' },
    { bit: 4, code: 'KeyA', key: 'a', keyCode: 65, label: 'A' },
    { bit: 8, code: 'KeyD', key: 'd', keyCode: 68, label: 'D' },
    { bit: 16, code: 'Space', key: ' ', keyCode: 32, label: 'SPC' },
  ];

  let activeRun = BUNDLED_RUN;
  let state = 'idle'; // 'idle' | 'arming' | 'countdown' | 'playing' | 'done'
  let heldMask = 0;
  let rafId = 0;
  let playStartPerf = 0;
  let lastHudMs = 0;
  let lastHudPerf = 0;
  let syncOffsetMs = 0;

  if (typeof chrome !== 'undefined' && chrome.storage && chrome.storage.local) {
    chrome.storage.local.get(['swerveline_rl_run', 'swerveline_rl_offset'], (res) => {
      if (res && res.swerveline_rl_run && Array.isArray(res.swerveline_rl_run.tickMasks)) {
        activeRun = res.swerveline_rl_run;
        renderDock();
      }
      if (res && typeof res.swerveline_rl_offset === 'number') {
        syncOffsetMs = res.swerveline_rl_offset;
      }
    });

    chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
      if (msg && msg.type === 'SET_RUN') {
        activeRun = msg.run;
        renderDock();
        sendResponse({ ok: true });
      } else if (msg && msg.type === 'SET_OFFSET') {
        syncOffsetMs = Number(msg.offsetMs) || 0;
        sendResponse({ ok: true });
      } else if (msg && msg.type === 'ARM_PLAY') {
        armAndPlay();
        sendResponse({ ok: true });
      } else if (msg && msg.type === 'STOP_PLAY') {
        stopPlayback('Stopped by user');
        sendResponse({ ok: true });
      }
    });
  }

  function dispatchKey(type, def) {
    const evt = new KeyboardEvent(type, {
      key: def.key,
      code: def.code,
      keyCode: def.keyCode,
      which: def.keyCode,
      bubbles: true,
      cancelable: true,
    });
    window.dispatchEvent(evt);
  }

  function applyKeyMask(nextMask) {
    for (const def of KEY_DEFS) {
      const wasOn = (heldMask & def.bit) !== 0;
      const nowOn = (nextMask & def.bit) !== 0;
      if (!wasOn && nowOn) {
        dispatchKey('keydown', def);
      } else if (wasOn && !nowOn) {
        dispatchKey('keyup', def);
      }
    }
    heldMask = nextMask;
    updateKeyLights(nextMask);
  }

  function releaseAllKeys() {
    applyKeyMask(0);
  }

  function parseHudTimerMs() {
    const el = document.querySelector('[data-testid="hud-timer"]');
    if (!el || !el.textContent) return null;
    const match = el.textContent.trim().match(/(\\d+):(\\d+)\\.(\\d+)/);
    if (!match) return null;
    const mins = parseInt(match[1], 10);
    const secs = parseInt(match[2], 10);
    const ms = parseInt(match[3], 10);
    return mins * 60000 + secs * 1000 + ms;
  }

  function formatMs(ms) {
    const c = Math.max(0, Math.round(ms));
    const m = Math.floor(c / 60000);
    const s = Math.floor((c % 60000) / 1000);
    const r = c % 1000;
    return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0') + '.' + String(r).padStart(3, '0');
  }

  function stopPlayback(reason) {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    releaseAllKeys();
    state = 'idle';
    setStatus(reason || 'Idle');
  }

  function syncSeedInGame() {
    if (!activeRun || !activeRun.seed) {
      setStatus('No recorded run loaded');
      return;
    }
    // Try opening Enter Seed modal on Title Screen
    const buttons = Array.from(document.querySelectorAll('button'));
    const enterSeedBtn = buttons.find((b) => b.textContent && b.textContent.includes('Enter Seed'));
    if (enterSeedBtn) {
      enterSeedBtn.click();
      setTimeout(() => {
        const input = document.querySelector('input[placeholder*="seed" i]');
        if (input) {
          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
          setter.call(input, activeRun.seed);
          input.dispatchEvent(new Event('input', { bubbles: true }));
          setStatus('Seed pasted: ' + activeRun.seed);
        }
      }, 150);
    } else {
      navigator.clipboard?.writeText(activeRun.seed).catch(() => {});
      setStatus('Copied seed: ' + activeRun.seed);
    }
  }

  function armAndPlay() {
    if (!activeRun || !Array.isArray(activeRun.tickMasks) || activeRun.tickMasks.length === 0) {
      setStatus('Load a recorded run first');
      return;
    }
    stopPlayback();
    state = 'arming';
    setStatus('Starting race & syncing countdown...');

    // If on title screen or results modal, click Race Now / Play Again
    const startBtn = document.querySelector('button[data-start="true"]');
    if (startBtn) {
      startBtn.click();
    } else if (document.body.dataset.state === 'playing') {
      // Press F to restart cleanly to 3-2-1 countdown
      window.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyF', key: 'f', keyCode: 70, bubbles: true }));
      setTimeout(() => {
        window.dispatchEvent(new KeyboardEvent('keyup', { code: 'KeyF', key: 'f', keyCode: 70, bubbles: true }));
      }, 60);
    }

    state = 'countdown';
    lastHudMs = 0;
    lastHudPerf = 0;
    playStartPerf = 0;

    const tickLoop = () => {
      if (state === 'idle' || state === 'done') return;

      const resultsEl = document.querySelector('[data-testid="results-final-time"]');
      if (resultsEl) {
        releaseAllKeys();
        state = 'done';
        setStatus('Finished: ' + resultsEl.textContent.trim());
        return;
      }

      const cdEl = document.querySelector('[data-testid="race-countdown"]');
      const cdVal = cdEl ? cdEl.getAttribute('data-countdown') : null;

      if (state === 'countdown') {
        if (cdVal === '3' || cdVal === '2' || cdVal === '1') {
          setStatus('Countdown ' + cdVal + '...');
          rafId = requestAnimationFrame(tickLoop);
          return;
        }
        const hudMs = parseHudTimerMs();
        if (cdVal === 'GO' || (hudMs !== null && hudMs > 0) || !cdEl) {
          if (document.body.dataset.state === 'playing') {
            state = 'playing';
            playStartPerf = performance.now();
            lastHudMs = hudMs || 0;
            lastHudPerf = playStartPerf;
          }
        }
        rafId = requestAnimationFrame(tickLoop);
        return;
      }

      if (state === 'playing') {
        const now = performance.now();
        const hudMs = parseHudTimerMs();
        if (hudMs !== null && hudMs !== lastHudMs) {
          lastHudMs = hudMs;
          lastHudPerf = now;
        }
        // Closed-loop clock locked to Swerveline HUD timer + smooth sub-frame interpolation
        const rawElapsed =
          lastHudMs > 0
            ? lastHudMs + Math.min(55, now - lastHudPerf)
            : now - playStartPerf;
        const simMs = Math.max(0, rawElapsed + syncOffsetMs);
        const tickDtMs = (activeRun.fixedDt || 1 / 60) * 1000;
        const tickIdx = Math.floor(simMs / tickDtMs);

        if (tickIdx >= activeRun.tickMasks.length) {
          releaseAllKeys();
          state = 'done';
          setStatus('Key script complete (' + formatMs(simMs) + ')');
          return;
        }

        const mask = activeRun.tickMasks[tickIdx] & 31;
        applyKeyMask(mask);
        setStatus(
          'Playing ' + formatMs(simMs) + ' / ' + formatMs(activeRun.timeMs) + ' (tick ' + tickIdx + ')'
        );
      }

      rafId = requestAnimationFrame(tickLoop);
    };

    rafId = requestAnimationFrame(tickLoop);
  }

  function updateKeyLights(mask) {
    const dock = document.getElementById('swervle-rl-dock');
    if (!dock) return;
    for (const def of KEY_DEFS) {
      const el = dock.querySelector('[data-k="' + def.bit + '"]');
      if (el) {
        if (mask & def.bit) el.classList.add('active');
        else el.classList.remove('active');
      }
    }
  }

  function setStatus(text) {
    const el = document.getElementById('srl-status-line');
    if (el) el.textContent = text;
  }

  function renderDock() {
    let dock = document.getElementById('swervle-rl-dock');
    if (!dock) {
      dock = document.createElement('div');
      dock.id = 'swervle-rl-dock';
      document.body.appendChild(dock);
    }
    const seedText = activeRun ? activeRun.seed : 'None';
    const timeText = activeRun ? formatMs(activeRun.timeMs) : '--:--.---';
    const modeText = activeRun ? activeRun.policyMode.toUpperCase() : '-';

    dock.innerHTML = \`
      <div class="srl-head">
        <span class="srl-title">SWERVELINE RL DRIVER</span>
        <button id="srl-seed-btn" class="srl-btn srl-btn-secondary" style="padding:3px 7px;font-size:10px;">Sync Seed</button>
      </div>
      <div class="srl-meta">
        Seed: \${seedText}<br/>
        AI Record: \${timeText} · Mode: \${modeText}
      </div>
      <div class="srl-keys">
        <div class="srl-key" data-k="1">W</div>
        <div class="srl-key" data-k="4">A</div>
        <div class="srl-key" data-k="2">S</div>
        <div class="srl-key" data-k="8">D</div>
        <div class="srl-key" data-k="16">SPC</div>
      </div>
      <div class="srl-actions">
        <button id="srl-play-btn" class="srl-btn srl-btn-primary">Arm Auto-Race [F9]</button>
        <button id="srl-stop-btn" class="srl-btn srl-btn-secondary">Stop [Esc]</button>
      </div>
      <div id="srl-status-line" class="srl-status">Ready · F9 to auto-drive</div>
    \`;

    dock.querySelector('#srl-play-btn').addEventListener('click', armAndPlay);
    dock.querySelector('#srl-stop-btn').addEventListener('click', () => stopPlayback('Stopped'));
    dock.querySelector('#srl-seed-btn').addEventListener('click', syncSeedInGame);
  }

  window.addEventListener('keydown', (e) => {
    if (e.code === 'F9') {
      e.preventDefault();
      armAndPlay();
    } else if (e.code === 'Escape' && (state === 'playing' || state === 'countdown')) {
      stopPlayback('Aborted via Esc');
    }
  });

  if (document.body) renderDock();
  else window.addEventListener('DOMContentLoaded', renderDock);
})();
`;

  const popupHtml = `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Swerveline RL Driver</title>
  <style>
    body { width: 320px; margin: 0; padding: 14px; background: #0b1120; color: #f1f5f9; font-family: system-ui, sans-serif; font-size: 13px; }
    h1 { margin: 0 0 8px; font-size: 15px; color: #f59e0b; }
    .meta { font-family: monospace; font-size: 11px; color: #cbd5e1; background: #1e293b; padding: 8px; border-radius: 6px; margin-bottom: 10px; }
    textarea { width: 100%; height: 84px; background: #020617; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px; font-family: monospace; font-size: 11px; box-sizing: border-box; }
    .row { display: flex; gap: 6px; margin-top: 8px; }
    button { flex: 1; padding: 8px; border-radius: 6px; border: none; font-weight: 600; cursor: pointer; font-size: 12px; }
    .primary { background: #f59e0b; color: #020617; }
    .sec { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; }
    .msg { margin-top: 8px; font-size: 11px; color: #10b981; min-height: 16px; }
  </style>
</head>
<body>
  <h1>Swerveline RL Driver</h1>
  <div id="run-info" class="meta">Loading active run...</div>
  <label style="display:block;font-size:11px;color:#94a3b8;margin-bottom:4px;">Paste New Recorded Key Run JSON (optional):</label>
  <textarea id="json-input" placeholder='{"seed": "...", "tickMasks": [...]}'></textarea>
  <div class="row">
    <button id="load-btn" class="sec">Import JSON</button>
    <button id="arm-btn" class="primary">Arm on Active Tab</button>
  </div>
  <div id="msg" class="msg"></div>
  <script src="popup.js"></script>
</body>
</html>`;

  const popupJs = `function formatMs(ms) {
  const c = Math.max(0, Math.round(ms || 0));
  const m = Math.floor(c / 60000);
  const s = Math.floor((c % 60000) / 1000);
  const r = c % 1000;
  return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0') + '.' + String(r).padStart(3, '0');
}

async function init() {
  const infoEl = document.getElementById('run-info');
  const msgEl = document.getElementById('msg');
  let current = null;

  const stored = await chrome.storage.local.get(['swerveline_rl_run']);
  if (stored && stored.swerveline_rl_run) {
    current = stored.swerveline_rl_run;
  } else {
    try {
      const resp = await fetch(chrome.runtime.getURL('bundled_run.json'));
      current = await resp.json();
    } catch {}
  }

  const renderInfo = (r) => {
    if (!r) {
      infoEl.textContent = 'No key run loaded yet.';
      return;
    }
    infoEl.innerHTML = 'Seed: ' + r.seed + '<br/>AI Time: ' + formatMs(r.timeMs) + ' · ' + (r.tickMasks?.length || 0) + ' ticks';
  };
  renderInfo(current);

  document.getElementById('load-btn').addEventListener('click', async () => {
    const raw = document.getElementById('json-input').value.trim();
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed.tickMasks)) throw new Error('Missing tickMasks');
      await chrome.storage.local.set({ swerveline_rl_run: parsed });
      renderInfo(parsed);
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.id) {
        chrome.tabs.sendMessage(tab.id, { type: 'SET_RUN', run: parsed }).catch(() => {});
      }
      msgEl.textContent = 'Imported run for ' + parsed.seed;
    } catch (err) {
      msgEl.textContent = 'Invalid JSON: ' + err.message;
    }
  });

  document.getElementById('arm-btn').addEventListener('click', async () => {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab && tab.id) {
      chrome.tabs.sendMessage(tab.id, { type: 'ARM_PLAY' }).catch(() => {});
      msgEl.textContent = 'Armed on active tab!';
    }
  });
}

init();`;

  const readmeTxt = `SWERVELINE RL DRIVER — CHROME EXTENSION INSTALL GUIDE

1. Unzip this folder to a permanent directory on your computer.
2. Open Chrome and navigate to: chrome://extensions
3. Enable "Developer mode" (top-right toggle).
4. Click "Load unpacked" and select this unzipped folder.
5. Open https://swervle-fake2.vercel.app/
6. Use the bottom-left SWERVELINE RL DRIVER overlay:
   - Click "Sync Seed" to match the track seed if using a custom/seeded map.
   - Click "Arm Auto-Race [F9]" (or press F9) to auto-start the race, wait through the 3-2-1 countdown, and let the RL key script drive directly!
   - Press Esc or Stop anytime to release all keys.
`;

  return {
    manifestJson,
    contentJs,
    overlayCss,
    popupHtml,
    popupJs,
    bundledRunJson,
    readmeTxt,
  };
}

function createIconPngBlob(size: number): Promise<Blob> {
  return new Promise((resolve) => {
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#0b1120';
      ctx.fillRect(0, 0, size, size);
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = Math.max(2, size * 0.08);
      ctx.strokeRect(size * 0.1, size * 0.1, size * 0.8, size * 0.8);
      ctx.fillStyle = '#f59e0b';
      ctx.font = `bold ${Math.round(size * 0.42)}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('RL', size / 2, size / 2 + size * 0.03);
    }
    canvas.toBlob((blob) => resolve(blob || new Blob()), 'image/png');
  });
}

export async function downloadExtensionZip(run: RecordedKeyRun | null): Promise<void> {
  const files = buildExtensionFiles(run);
  const zip = new JSZip();
  zip.file('manifest.json', files.manifestJson);
  zip.file('content.js', files.contentJs);
  zip.file('overlay.css', files.overlayCss);
  zip.file('popup.html', files.popupHtml);
  zip.file('popup.js', files.popupJs);
  zip.file('bundled_run.json', files.bundledRunJson);
  zip.file('README.txt', files.readmeTxt);

  const [icon48, icon128] = await Promise.all([
    createIconPngBlob(48),
    createIconPngBlob(128),
  ]);
  zip.file('icon48.png', icon48);
  zip.file('icon128.png', icon128);

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `swerveline-rl-extension-${run ? run.seed.toLowerCase() : 'bundle'}.zip`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
