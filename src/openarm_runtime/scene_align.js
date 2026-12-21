// Injected alongside the workspace's camera controls. No requests until enabled.
function mountSceneAlign(bar, grid, agents) {
  const toggle = document.createElement('button');
  toggle.className = 'oa-nav-btn oa-align-toggle';
  toggle.type = 'button';
  toggle.setAttribute('aria-pressed', 'false');
  toggle.innerHTML = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
      <circle cx="12" cy="12" r="8"/><path d="M12 0v8m0 8v8M0 12h8m8 0h8"/>
    </svg>Scene Align`;
  bar.append(toggle);

  const strip = document.createElement('div');
  strip.className = 'oa-align-bar';
  strip.hidden = true;
  strip.innerHTML = `
    <select aria-label="Scene reference"></select>
    <div class="oa-seg" role="group" aria-label="Overlay mode">
      <button type="button" class="oa-seg-btn" aria-pressed="true">Ghost</button>
      <button type="button" class="oa-seg-btn" aria-pressed="false">Edges</button>
      <button type="button" class="oa-seg-btn" aria-pressed="false">Diff</button>
    </div>
    <label>Opacity <input type="range" min="15" max="90" value="45"><output>45%</output></label>
    <span class="oa-align-status" role="status"></span>
    <button type="button" class="oa-nav-btn">Save Ref</button>`;
  bar.after(strip);
  const select = strip.querySelector('select');
  const slider = strip.querySelector('input');
  const status = strip.querySelector('.oa-align-status');
  const save = strip.querySelector('.oa-nav-btn');
  const layers = new Map();
  let refs = [], mode = 'Ghost', timer, controller, running = false;

  function report(text, state = '') {
    if (status.textContent !== text) status.textContent = text;
    status.dataset.state = state;
  }

  function remove(role) {
    const layer = layers.get(role);
    if (!layer) return;
    clearTimeout(layer.expiry);
    layer.img.removeAttribute('src');
    layer.img.remove();
    layer.svg.remove();
    layer.badge.remove();
    layers.delete(role);
  }

  function blend(img) {
    img.style.opacity = slider.value / 100;
    img.style.mixBlendMode = mode === 'Diff' ? 'difference' : 'normal';
  }

  function createLayer(frame, role, id) {
    const img = new Image();
    img.alt = '';
    img.draggable = false;
    img.className = 'oa-align-layer';
    blend(img);
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'oa-align-layer');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('viewBox', '0 0 640 480');
    svg.setAttribute('preserveAspectRatio', 'xMidYMid slice');
    const badge = document.createElement('span');
    badge.className = 'oa-align-layer oa-align-badge';
    badge.hidden = true;
    frame.append(img, svg, badge);
    const layer = {frame, img, svg, badge};
    layers.set(role, layer);
    const suffix = mode === 'Edges' ? '_edges.png' : '.jpg';
    img.src = `/api/align/ref/${encodeURIComponent(id)}/${role}${suffix}`;
    return layer;
  }

  function guide(box, [x, y], color, target) {
    const [x0, y0, x1, y1] = box;
    return `<g fill="none" stroke="${color}" stroke-width="2.5">
      <rect x="${x0}" y="${y0}" width="${x1-x0}" height="${y1-y0}"
            ${target ? 'stroke-dasharray="7 5"' : ''}/>
      <path d="M${x-10} ${y}h20 M${x} ${y-10}v20"/>
    </g>`;
  }

  function draw({svg, badge}, m) {
    badge.hidden = !m.ok;
    const target = m.ref_box ? guide(m.ref_box, m.ref_center, '#00eeff', true) : '';
    if (!m.ok) {
      svg.innerHTML = target;
      return;
    }
    const color = m.aligned ? '#51ef93' : '#ffbc42';
    let arrow = '';
    if (m.err_px > 5) {
      const [x, y] = m.live_center, [tx, ty] = m.ref_center;
      const angle = Math.atan2(ty-y, tx-x) * 180 / Math.PI;
      const size = Math.min(12, m.err_px * 0.7);
      arrow = `<path d="M${x} ${y}L${tx} ${ty}" stroke="${color}" stroke-width="3"/>
        <path transform="translate(${tx} ${ty}) rotate(${angle})"
              d="M0 0L-${size} -6v12Z" fill="${color}"/>`;
    }
    svg.innerHTML = target + guide(m.live_box, m.live_center, color, false) + arrow;
    badge.textContent = `Δx ${m.dx_px.toFixed(2)}  Δy ${m.dy_px.toFixed(2)} · ${m.err_px.toFixed(2)} px`
                      + ` · ${m.scale_pct.toFixed(2)}% · ${m.roll_deg.toFixed(2)}°`;
    badge.style.color = color;
  }

  function visibleViews() {
    const views = new Map();
    for (const {role, label} of agents) {
      const frame = grid.querySelector(`section.camera[aria-label="${label}"] .camera-frame`);
      if (!frame || !frame.getClientRects().length || frame.dataset.live === 'false') continue;
      if (document.fullscreenElement && !document.fullscreenElement.contains(frame)) continue;
      views.set(role, frame);
    }
    return views;
  }

  async function poll() {
    if (!bar.isConnected) return stop();
    if (running || strip.hidden || document.hidden) return;
    const ref = refs.find(r => r.id === select.value);
    if (!ref) return;
    const start = performance.now();
    controller = new AbortController();
    const {signal} = controller;
    running = true;
    try {
      const views = visibleViews();
      for (const [role, layer] of layers) {
        if (views.get(role) !== layer.frame || !layer.img.isConnected) remove(role);
      }
      if (!views.size) report('等待相机');
      const pinned = [...views].find(([, frame]) => frame.closest('[data-pinned=true]'));
      const primary = pinned?.[0] ?? views.keys().next().value;
      // Serialize even the initial reference image loads to leave room for /api/state.
      for (const [role, frame] of views) {
        if (signal.aborted || !bar.isConnected) break;
        const name = role === 'agent' ? 'A1' : 'A' + role.slice(-1);
        if (!ref.roles.includes(role)) {
          if (role === primary) report(name + ' · 无参考图');
          continue;
        }
        let layer = layers.get(role);
        try {
          if (!layer) {
            layer = createLayer(frame, role, ref.id);
            await layer.img.decode();
          }
          if (signal.aborted || !frame.isConnected) break;
          const query = new URLSearchParams({ref: ref.id, role});
          const response = await fetch('/api/align/measure?' + query, {cache: 'no-store', signal});
          const m = await response.json();
          if (signal.aborted || !frame.isConnected) break;
          clearTimeout(layer.expiry);
          draw(layer, m);
          if (role === primary) report(name + ' · ' + m.hint, m.status);
          // Never leave an old green reading on screen if another view stalls.
          if (m.ok) layer.expiry = setTimeout(() => {
            draw(layer, {...m, ok: false});
            if (role === primary) report(name + ' · 数据过期');
          }, 2000);
        } catch {
          if (signal.aborted) break;
          clearTimeout(layer?.expiry);
          if (layer && layer.img.naturalWidth) draw(layer, {ok: false});
          else remove(role);
          if (role === primary) report(name + ' · 暂不可用');
        }
      }
    } finally {
      running = false;
      if (!bar.isConnected) stop();
      else if (!strip.hidden && !document.hidden) {
        const delay = signal.aborted ? 0 : Math.max(0, 500 - (performance.now() - start));
        timer = setTimeout(poll, delay);
      }
    }
  }

  function reset() {
    clearTimeout(timer);
    controller?.abort();
    for (const role of layers.keys()) remove(role);
    if (strip.hidden || document.hidden) return;
    report(select.value ? '等待标签' : '暂无参考图');
    poll();
  }

  async function loadRefs(preferred) {
    report('加载参考图…');
    try {
      const response = await fetch('/api/align/refs', {cache: 'no-store'});
      if (!response.ok) throw Error();
      refs = (await response.json()).refs;
      select.replaceChildren(...refs.map(r => new Option(r.label, r.id)));
      if (!refs.length) select.add(new Option('No references', ''));
      if (refs.some(r => r.id === preferred)) select.value = preferred;
      reset();
    } catch {
      report('参考图加载失败');
    }
  }

  function stop() {
    strip.hidden = true;
    toggle.setAttribute('aria-pressed', 'false');
    document.removeEventListener('visibilitychange', reset);
    document.removeEventListener('fullscreenchange', reset);
    reset();
  }

  toggle.onclick = () => {
    if (!strip.hidden) return stop();
    strip.hidden = false;
    toggle.setAttribute('aria-pressed', 'true');
    document.addEventListener('visibilitychange', reset);
    document.addEventListener('fullscreenchange', reset);
    loadRefs(select.value);
  };
  bar.addEventListener('click', e => {
    if (!strip.hidden && e.target.closest('.oa-chip, [data-preset]')) reset();
  });
  select.onchange = reset;
  slider.oninput = () => {
    strip.querySelector('output').value = slider.value + '%';
    for (const {img} of layers.values()) blend(img);
  };
  const buttons = strip.querySelectorAll('.oa-seg-btn');
  for (const button of buttons) {
    button.onclick = () => {
      if (mode === button.textContent) return;
      const reload = mode === 'Edges' || button.textContent === 'Edges';
      mode = button.textContent;
      for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
      if (reload) reset();
      else for (const {img} of layers.values()) blend(img);
    };
  }
  save.onclick = async () => {
    const id = window.prompt('Reference ID (1–48 characters: A–Z, a–z, 0–9, . _ -)')?.trim();
    if (!id) return;
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$/.test(id)) {
      window.alert('Use letters, digits, dots, underscores or hyphens. Start with a letter or digit.');
      return;
    }
    save.disabled = true;
    save.textContent = 'Saving…';
    try {
      const response = await fetch('/api/align/capture', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({id, label: id})
      });
      if (!response.ok) throw Error(await response.text());
      const saved = await response.json();
      await loadRefs(saved.id);
      if (saved.roles.length < agents.length) window.alert('已保存 ' + saved.roles.length + ' / 5 路参考图');
    } catch (error) {
      window.alert(error.message);
    } finally {
      save.disabled = false;
      save.textContent = 'Save Ref';
    }
  };
}
