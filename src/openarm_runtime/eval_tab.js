// Mount the OpenArm v1.0 policy rollout panel directly inside the existing
// Inference tab, aligned with the embodied_ops workspace layout and tokens.
(() => {
  'use strict';
  const root = document.getElementById('root');
  const panel = document.createElement('div');
  panel.id = 'oa-eval-panel';
  panel.setAttribute('role', 'tabpanel');

  let workspace;
  let inferenceTab = null;
  let deepLinkHandled = false;
  window.__oaEvalActive = false;
  const visible = () => window.__oaEvalActive && panel.isConnected && !document.hidden;
  const tabObserver = new MutationObserver(() => syncTabState());

  function isInferenceSelected() {
    return (
      !!inferenceTab &&
      (inferenceTab.dataset.state === 'active' || inferenceTab.getAttribute('aria-selected') === 'true')
    );
  }
  function syncTabState() {
    if (!workspace) return;
    const active = isInferenceSelected();
    if (active === window.__oaEvalActive && workspace.classList.contains('oa-eval-active') === active) {
      return;
    }
    window.__oaEvalActive = active;
    workspace.classList.toggle('oa-eval-active', active);
    window.dispatchEvent(new Event('oa-eval-change'));
    syncVisibility();
  }
  function selectInferenceTab() {
    if (!inferenceTab || isInferenceSelected()) return;
    inferenceTab.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
    inferenceTab.click();
  }
  function mount() {
    const tabs = root.querySelector('.workspace .primary-tabs');
    const main = root.querySelector('.workspace main.workspace-main');
    if (!tabs || !main) return;
    workspace = tabs.closest('.workspace');
    const found = [...tabs.querySelectorAll('[role="tab"]')].find(
      (b) => b.textContent.trim() === 'Inference',
    );
    if (!found) return;
    if (inferenceTab !== found) {
      tabObserver.disconnect();
      inferenceTab = found;
      inferenceTab.classList.add('oa-eval-trigger');
      if (inferenceTab.id) panel.setAttribute('aria-labelledby', inferenceTab.id);
      tabObserver.observe(inferenceTab, {
        attributes: true,
        attributeFilter: ['data-state', 'aria-selected'],
      });
    }
    if (!panel.isConnected) main.append(panel);
    if (!deepLinkHandled && (location.hash === '#eval' || location.hash === '#inference')) {
      deepLinkHandled = true;
      selectInferenceTab();
    }
    syncTabState();
  }
  new MutationObserver(() => {
    if (!inferenceTab?.isConnected || !panel.isConnected) mount();
    else syncTabState();
  }).observe(root, { childList: true, subtree: true });
  window.addEventListener('hashchange', () => {
    if (location.hash === '#eval' || location.hash === '#inference') {
      selectInferenceTab();
      syncTabState();
    }
  });
  document.addEventListener('visibilitychange', syncVisibility);

  const CAM_LABELS = {
    agent_5: 'Agent 5',
    agent: 'Agent 1',
    agent_2: 'Agent 2',
    agent_3: 'Agent 3',
    agent_4: 'Agent 4',
    wrist_right: 'Right wrist',
  };

  const CHEVRON =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>';

  panel.innerHTML = `
    <section class="oa-inf-card" id="oa-eval-control">
      <div class="oa-inf-top">
        <label class="oa-inf-field">
          <span class="oa-inf-label">Task</span>
          <span class="oa-inf-select-wrap">
            <select id="oa-eval-task" aria-label="Task"></select>${CHEVRON}
          </span>
        </label>
        <label class="oa-inf-field">
          <span class="oa-inf-label">Checkpoint</span>
          <span class="oa-inf-select-wrap">
            <select id="oa-eval-model" aria-label="Checkpoint"></select>${CHEVRON}
          </span>
        </label>
        <div class="oa-inf-actions">
          <button type="button" class="oa-inf-btn" id="oa-eval-load" disabled><span class="oa-inf-dot" id="oa-eval-warmDot" hidden></span><span id="oa-eval-loadText">Load</span></button>
          <button type="button" class="oa-inf-btn oa-inf-btn--primary" id="oa-eval-start" disabled>
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>
            <span id="oa-eval-startText">Start rollout</span>
          </button>
          <button type="button" class="oa-inf-btn oa-inf-btn--stop" id="oa-eval-stop" disabled>
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg>
            <span>Stop</span>
          </button>
          <button type="button" class="oa-inf-btn" id="oa-eval-park" hidden>Park</button>
        </div>
      </div>

      <div class="oa-inf-alert" role="alert" id="oa-eval-banner" hidden>
        <span id="oa-eval-fault"></span>
        <button type="button" class="oa-inf-btn oa-inf-btn--sm" id="oa-eval-clear" hidden>Clear alert</button>
      </div>
      <div class="oa-inf-alert" role="alert" id="oa-eval-message" hidden></div>

      <div class="oa-inf-adv" id="oa-eval-adv" hidden>
        <label class="oa-inf-field"><span class="oa-inf-label">Duration (s)</span><input id="oa-eval-duration" type="number" min="0.01" step="any" required></label>
        <label class="oa-inf-field"><span class="oa-inf-label">Desk margin (mm)</span><input id="oa-eval-margin" type="number" min="0" step="any" required></label>
        <label class="oa-inf-field"><span class="oa-inf-label">Agent LUT</span><span class="oa-inf-select-wrap"><select id="oa-eval-lut"><option value="auto">auto</option><option value="none">none</option><option value="mug">mug</option></select>${CHEVRON}</span></label>
        <label class="oa-inf-field"><span class="oa-inf-label">Geometry</span><span class="oa-inf-select-wrap"><select id="oa-eval-geo"><option value="true">Enabled</option><option value="false">Disabled</option></select>${CHEVRON}</span></label>
        <label class="oa-inf-field span-2"><span class="oa-inf-label">Config</span><span class="oa-inf-select-wrap"><select id="oa-eval-config"></select>${CHEVRON}</span></label>
        <label class="oa-inf-field span-2"><span class="oa-inf-label">Calibration</span><span class="oa-inf-select-wrap"><select id="oa-eval-cal"></select>${CHEVRON}</span></label>
      </div>
    </section>

    <div class="oa-inf-viewbar" id="oa-eval-views">
      <div class="oa-inf-viewgroup" role="group" aria-label="Policy input view">
        <span class="oa-inf-vtag">Input view · Seen</span>
        <button type="button" class="oa-inf-chip" data-cam="agent_5"><span class="dot"></span><span>A5</span></button>
        <button type="button" class="oa-inf-chip" data-cam="agent"><span class="dot"></span><span>A1</span></button>
        <button type="button" class="oa-inf-chip" data-cam="agent_3"><span class="dot"></span><span>A3</span></button>
        <span class="oa-inf-sep" aria-hidden="true"></span>
        <span class="oa-inf-vtag">Held-Out</span>
        <button type="button" class="oa-inf-chip" data-cam="agent_2"><span class="dot"></span><span>A2</span></button>
        <button type="button" class="oa-inf-chip" data-cam="agent_4"><span class="dot"></span><span>A4</span></button>
      </div>
      <div class="oa-inf-viewgroup">
        <span class="oa-inf-pill" id="oa-eval-state" hidden></span>
        <span class="oa-inf-pill busy" id="oa-eval-lutBadge" hidden>Mug LUT</span>
        <button type="button" class="oa-inf-btn oa-inf-btn--ghost" id="oa-eval-advToggle" aria-expanded="false">Advanced</button>
        <button type="button" class="oa-inf-btn oa-inf-btn--ghost" id="oa-eval-pause">Pause</button>
      </div>
    </div>

    <div class="oa-inf-feeds">
      <div class="oa-inf-cam">
        <div class="oa-inf-cam-head">
          <span class="oa-inf-cam-title" id="oa-eval-agentTitle">Agent 5</span>
          <span class="oa-inf-cam-stat"><span class="oa-inf-fps" id="oa-eval-agentFps">—</span><span class="oa-inf-dot good" id="oa-eval-agentDot"></span><span id="oa-eval-agentLive">Live</span></span>
        </div>
        <figure><canvas width="640" height="480"></canvas><span class="overlay">Waiting for stream</span></figure>
      </div>
      <div class="oa-inf-cam">
        <div class="oa-inf-cam-head">
          <span class="oa-inf-cam-title">Right wrist</span>
          <span class="oa-inf-cam-stat"><span class="oa-inf-fps" id="oa-eval-wristFps">—</span><span class="oa-inf-dot good" id="oa-eval-wristDot"></span><span id="oa-eval-wristLive">Live</span></span>
        </div>
        <figure><canvas width="640" height="480"></canvas><span class="overlay">Waiting for stream</span></figure>
      </div>
    </div>

    <section class="oa-inf-card" id="oa-eval-evidence" hidden>
      <div class="oa-inf-rec-head">
        <div class="oa-inf-rec-title">
          <h3>Latest video</h3>
          <span class="oa-inf-muted" id="oa-eval-trialName"></span>
        </div>
        <a class="oa-inf-btn oa-inf-btn--sm" id="oa-eval-download" hidden download>Download MP4</a>
      </div>
      <video id="oa-eval-video" controls playsinline preload="metadata" hidden></video>
    </section>

    <details class="oa-inf-logcard" id="oa-eval-logDetails">
      <summary>
        <span>Runtime log</span>
        <span class="oa-inf-muted" id="oa-eval-phaseTitle">Last 25 lines</span>
      </summary>
      <pre id="oa-eval-log" tabindex="0">Waiting for rollout…</pre>
    </details>
  `;

  const $ = (id) => panel.querySelector('#oa-eval-' + id);
  const all = (selector) => [...panel.querySelectorAll(selector)];
  function text(id, value) {
    $(id).textContent = value;
  }
  function element(tag, value, style = '') {
    const el = document.createElement(tag);
    el.textContent = value;
    el.className = style;
    return el;
  }
  function options(id, rows, value) {
    const menu = $(id);
    menu.replaceChildren(...rows.map(([key, label]) => new Option(label, key)));
    if (rows.some(([key]) => key === value)) menu.value = value;
  }

  const tasks = [
    ['pour_v2', 'Pour'],
    ['mug', 'Mug'],
    ['tube_v2', 'Tube'],
  ];
  options('task', tasks, 'pour_v2');

  let camera = 'agent_5',
    state = null,
    paused = false,
    online = false,
    catalog = '',
    pending = false,
    evidenceKey = '';

  const model = () => state?.models.find((m) => m.alias === $('model').value);
  const geometry = () => $('geo').value === 'true';
  const mug = () => $('lut').value === 'mug' || ($('lut').value === 'auto' && $('task').value === 'mug');
  const busy = () => !state || !['IDLE', 'READY', 'ERROR'].includes(state.state);

  function message(value = '') {
    text('message', value);
    $('message').hidden = !value;
  }

  async function api(path, body, timeout = 3500) {
    const controller = new AbortController(),
      timer = setTimeout(() => controller.abort(), timeout);
    try {
      const res = await fetch('/api/eval/' + path, {
        signal: controller.signal,
        cache: 'no-store',
        ...(body === undefined
          ? {}
          : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
      });
      const result = await res.json();
      if (!res.ok) throw Error(result.error || res.status);
      return result;
    } finally {
      clearTimeout(timer);
    }
  }

  function selectModel() {
    if (!state.blind_mode) {
      const current = model();
      if (current?.config_name) $('config').value = current.config_name;
      $('geo').value = String(state.configs[$('config').value]);
    }
    updateControls();
  }

  function updateModels(reset = false) {
    const before = $('model').value;
    const list = state.models.filter((m) => m.task_hint === $('task').value);
    const preferred = (!reset && before) || list.find((m) => m.is_warm)?.alias;
    options(
      'model',
      list.length
        ? list.map((m) => [m.alias, state.blind_mode ? m.label || m.alias : m.alias])
        : [['', 'No checkpoints']],
      preferred,
    );
    if (reset || before !== $('model').value) selectModel();
  }

  function changeTask(task) {
    if (!state) return;
    $('task').value = task;
    const p = state.presets[task];
    $('duration').value = p.duration_s;
    $('margin').value = p.desk_margin_mm;
    $('lut').value = p.agent_lut;
    calibrations(p.calibration);
    updateModels(true);
    updateControls();
  }

  function calibrations(value) {
    if (state.blind_mode) return options('cal', []);
    const p = state.presets[$('task').value];
    options(
      'cal',
      [
        ['', p.calibration ? 'Auto · ' + p.calibration.split('/').pop() : 'Missing calibration'],
        ...p.calibration_files.map((s) => [s, s.split('/').slice(-3).join('/')]),
      ],
      value || '',
    );
  }

  function updateControls() {
    const locked = busy() || pending || !online;
    for (const el of all('#oa-eval-views [data-cam],#oa-eval-control select,#oa-eval-control input')) {
      el.disabled = locked;
    }
    text('agentTitle', CAM_LABELS[camera] || camera);
    for (const b of all('#oa-eval-views [data-cam]')) {
      b.setAttribute('aria-pressed', String(b.dataset.cam === camera));
    }
    $('lutBadge').hidden = !mug();
    if (!state) return;

    const current = model(),
      cfg = $('config').value,
      task = $('task').value;
    const cal = $('cal').value || state.presets[task].calibration;
    $('cal').disabled = locked || !geometry();
    $('load').disabled = locked || !current || (state.controller_running && state.state !== 'READY');
    const invalid =
      !state.blind_mode && geometry() !== state.configs[cfg]
        ? 'Geometry mismatches config'
        : !state.blind_mode && geometry() && !cal
          ? 'Calibration file missing'
          : !$('duration').checkValidity() || !$('margin').checkValidity()
            ? 'Check advanced parameters'
            : '';
    $('start').disabled = $('load').disabled || !!invalid || state.runtime_alert !== null;
    $('stop').disabled = !['RUNNING', 'HOMING'].includes(state.state) &&
      !(state.state === 'LOADING_MODEL' && !state.armed);
    $('park').hidden = !state.armed;
    $('park').disabled = state.state === 'PARKING';
    if (invalid) message(invalid);
    else if (
      ['Geometry mismatches config', 'Calibration file missing', 'Check advanced parameters'].includes(
        $('message').textContent,
      )
    ) {
      message();
    }

    const warm =
      !!current &&
      state.server.warm &&
      state.server.alias === current.alias &&
      (state.blind_mode || state.server.config === cfg) &&
      state.server.task === task;
    $('warmDot').hidden = !warm;
    $('warmDot').className = 'oa-inf-dot good';
    text('loadText', warm ? 'Loaded' : 'Load');
    const shortCam = { agent_5: 'A5', agent: 'A1', agent_2: 'A2', agent_3: 'A3', agent_4: 'A4' }[camera] || camera;
    text('startText', 'Start rollout (' + shortCam + ')');
  }

  function renderEvidence(r) {
    if (!r || !r.video_url || !r.video_url.startsWith('/api/eval/media/')) return;
    $('evidence').hidden = false;
    text('trialName', [r.label || r.alias, r.camera, r.stop_reason].filter(Boolean).join(' · '));
    if (r.trial_id === evidenceKey) return;
    evidenceKey = r.trial_id;
    const dl = $('download');
    dl.href = r.video_url;
    dl.hidden = false;
    const video = $('video');
    video.pause();
    video.hidden = false;
    video.src = r.video_url;
  }

  function updateCamBadge(prefix, streamInfo) {
    const fps = Math.round(streamInfo?.capture?.effective_fps || 0);
    const ok = !!(streamInfo?.ready && streamInfo?.fresh);
    text(prefix + 'Fps', fps ? fps + ' fps' : '—');
    $(prefix + 'Dot').className = 'oa-inf-dot ' + (ok ? 'good' : 'bad');
    text(prefix + 'Live', ok ? 'Live' : 'Offline');
  }

  function showState(s) {
    const reset = !state || !!state.blind_mode !== !!s.blind_mode || state.blind_round_id !== s.blind_round_id;
    state = s;
    online = true;
    if (reset) {
      message();
      if (evidenceKey) {
        evidenceKey = '';
        $('evidence').hidden = true;
        text('trialName', '');
        $('download').removeAttribute('href');
        $('video').removeAttribute('src');
        $('video').load();
      }
      for (const id of ['geo', 'config', 'cal']) {
        $(id).closest('.oa-inf-field').hidden = !!s.blind_mode;
      }
      options('task', tasks);
      options(
        'config',
        Object.keys(s.configs).map((k) => [k, k]),
      );
      const fallback = (s.blind_mode && s.models[0]?.task_hint) || 'pour_v2';
      changeTask(s.server.warm && s.presets[s.server.task] ? s.server.task : fallback);
    }
    const key = JSON.stringify([s.models, s.presets]);
    if (catalog !== key) {
      catalog = key;
      updateModels();
      calibrations($('cal').value);
    }
    const active = s.current_trial_meta;
    if (active && busy()) {
      camera = active.camera;
      if ($('task').value !== active.task) changeTask(active.task);
      if ($('model').value !== active.alias) {
        updateModels();
        $('model').value = active.alias;
      }
      if (!s.blind_mode) {
        $('config').value = active.config;
        $('geo').value = String(active.geometry);
        $('cal').value = active.calibration || '';
      }
      $('duration').value = active.duration_s;
      $('margin').value = active.desk_margin_mm;
      $('lut').value = active.agent_lut;
    }

    const streams = s.cameras.streams || {};
    updateCamBadge('agent', streams[camera]);
    updateCamBadge('wrist', streams.wrist_right);

    const showPill = s.state !== 'IDLE';
    $('state').hidden = !showPill;
    if (showPill) {
      const ready = s.state === 'READY';
      const label = ready ? 'Ready' : s.state;
      text('state', busy() ? label + ' · ' + s.elapsed_s.toFixed(1) + ' s' : label);
      $('state').className = 'oa-inf-pill ' + (ready ? 'good' : s.state === 'ERROR' ? 'bad' : 'busy');
    }

    const faults = [
      s.runtime_alert !== null ? JSON.stringify(s.runtime_alert) : '',
      s.park_warning,
      s.error,
    ].filter(Boolean);
    text('fault', [...new Set(faults)].join(' · '));
    $('banner').hidden = !faults.length;
    $('clear').hidden =
      s.runtime_alert === null || !['IDLE', 'ERROR'].includes(s.state) || s.controller_running;

    text('phaseTitle', s.current_trial_id || 'Last 25 lines');
    const log = s.log_tail.join('\n') || 'Waiting for rollout…';
    if ($('log').textContent !== log) {
      text('log', log);
      $('log').scrollTop = $('log').scrollHeight;
    }
    if (busy() || s.state === 'ERROR') $('logDetails').open = true;

    if (s.last_trial) renderEvidence(s.last_trial);
    updateControls();
  }

  let pollTimer,
    revision = 0;
  const previews = [];

  async function poll() {
    clearTimeout(pollTimer);
    const request = ++revision;
    try {
      const s = await api('state', undefined, 1600);
      if (request !== revision) return;
      if (inferenceTab) {
        inferenceTab.toggleAttribute('data-live', !['IDLE', 'ERROR'].includes(s.state));
        inferenceTab.title = s.state;
      }
      if (visible()) showState(s);
    } catch {
      if (request !== revision) return;
      if (inferenceTab) inferenceTab.title = 'Disconnected';
      if (visible()) {
        offline();
        text('state', 'Disconnected');
        $('state').className = 'oa-inf-pill bad';
        $('state').hidden = false;
        text('fault', 'Connection lost');
        $('banner').hidden = false;
      }
    } finally {
      if (request === revision && !document.hidden) pollTimer = setTimeout(poll, visible() ? 500 : 4000);
    }
  }

  function offline() {
    online = false;
    $('clear').hidden = true;
    updateControls();
  }

  function syncVisibility() {
    clearTimeout(pollTimer);
    revision++;
    offline();
    if (!visible()) $('video').pause();
    previews.forEach((sync) => sync());
    if (!document.hidden) poll();
  }

  async function action(name) {
    message();
    const body = {};
    if (name === 'load_model' || name === 'start_trial') {
      pending = true;
      updateControls();
      Object.assign(body, { alias: $('model').value, task: $('task').value });
      if (!state.blind_mode) {
        body.config = $('config').value;
        if (name === 'start_trial') {
          Object.assign(body, { geometry: geometry(), calibration: $('cal').value });
        }
      }
      if (state.blind_mode || name === 'start_trial') {
        Object.assign(body, {
          camera,
          agent_lut: $('lut').value,
          duration_s: +$('duration').value,
          desk_margin_mm: +$('margin').value,
        });
      }
    }
    try {
      await api(name, body);
    } catch (e) {
      message(e.message);
    } finally {
      if (name === 'start_trial' || name === 'load_model') pending = false;
      offline();
      poll();
    }
  }

  for (const b of all('#oa-eval-views [data-cam]')) {
    b.onclick = () => {
      camera = b.dataset.cam;
      updateControls();
      if (state) updateCamBadge('agent', state.cameras?.streams?.[camera]);
    };
  }
  $('model').onchange = selectModel;
  $('task').onchange = () => changeTask($('task').value);
  $('config').onchange = () => {
    $('geo').value = String(state.configs[$('config').value]);
    updateControls();
  };
  for (const id of ['lut', 'margin', 'duration', 'geo', 'cal']) $(id).oninput = updateControls;
  $('load').onclick = () => action('load_model');
  $('start').onclick = () => action('start_trial');
  $('stop').onclick = () => action('stop');
  $('park').onclick = () => action('park');
  $('clear').onclick = () => action('clear_alert');
  $('advToggle').onclick = () => {
    const open = $('adv').hidden;
    $('adv').hidden = !open;
    $('advToggle').setAttribute('aria-expanded', String(open));
  };

  $('pause').onclick = () => {
    paused = !paused;
    previews.forEach((sync) => sync());
    text('pause', paused ? 'Resume' : 'Pause');
  };

  const curve = Uint8Array.from(
    { length: 256 },
    (_, i) => 255 * Math.pow(Math.min((i * 1.25) / 255, 1), 0.55),
  );
  function preview(fig, index) {
    const canvas = fig.querySelector('canvas'),
      ctx = canvas.getContext('2d', { willReadFrequently: true });
    const overlay = fig.querySelector('.overlay');
    let last = 0,
      displayed = '',
      failed = false;
    const role = () => (index ? 'wrist_right' : camera);
    const key = () => role() + (index === 0 && mug() ? '?lut=mug' : '');
    function status() {
      const health = state?.cameras?.streams?.[role()];
      const label = paused
        ? 'Paused'
        : failed
          ? 'Camera disconnected'
          : displayed !== key()
            ? 'Waiting for stream'
            : !online || performance.now() - last > 1800 || !health?.fresh || !health.ready
              ? 'Stream stale'
              : '';
      overlay.hidden = !label;
      overlay.textContent = label;
    }
    let timer, active;
    async function next() {
      if (!paused && visible()) {
        const requested = key(),
          name = role(),
          url = '/api/eval/camera/' + name + '.jpg' + requested.slice(name.length);
        const controller = new AbortController(),
          timeout = setTimeout(() => controller.abort(), 2000);
        active = controller;
        let src;
        try {
          const res = await fetch(url, { cache: 'no-store', signal: controller.signal });
          if (!res.ok) throw Error();
          const image = new Image();
          src = URL.createObjectURL(await res.blob());
          image.src = src;
          await image.decode();
          if (!controller.signal.aborted && visible() && !paused && key() === requested) {
            if (canvas.width !== image.naturalWidth) canvas.width = image.naturalWidth;
            if (canvas.height !== image.naturalHeight) canvas.height = image.naturalHeight;
            ctx.drawImage(image, 0, 0);
            if (res.headers.get('X-Lut-Applied') === 'client') {
              const frame = ctx.getImageData(0, 0, canvas.width, canvas.height),
                pixels = frame.data;
              for (let i = 0; i < pixels.length; i += 4)
                for (let j = i; j < i + 3; j++) pixels[j] = curve[pixels[j]];
              ctx.putImageData(frame, 0, 0);
            }
            displayed = requested;
            last = performance.now();
            failed = false;
          }
        } catch {
          if (active === controller) failed = true;
        } finally {
          clearTimeout(timeout);
          if (src) URL.revokeObjectURL(src);
        }
        if (active !== controller) return;
        active = null;
      }
      status();
      if (visible() && !paused) timer = setTimeout(next, failed ? 850 : 110);
    }
    let statusTimer;
    previews.push(() => {
      clearTimeout(timer);
      clearInterval(statusTimer);
      active?.abort();
      active = null;
      displayed = '';
      status();
      if (visible() && !paused) {
        statusTimer = setInterval(status, 300);
        next();
      }
    });
  }

  updateControls();
  all('figure').forEach(preview);
  mount();
  syncVisibility();
})();
