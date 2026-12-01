'use strict';

/* HOOD workbench client — no framework, no bundler, no network beyond loopback. */

const app = {
  state: null,
  selected: null,
  values: [],
  valuesToken: 0,
  mode: 'set_slice',
  draft: null,
  busy: false,
  outcome: null,
  open: {},
};

/* Keep disclosures open across re-renders (toggle does not bubble). */
document.addEventListener(
  'toggle',
  (event) => {
    const element = event.target;
    if (element && element.dataset && element.dataset.disclosure) {
      app.open[element.dataset.disclosure] = element.open;
    }
  },
  true,
);

const $ = (selector, root = document) => root.querySelector(selector);

const escapeHtml = (value) =>
  String(value === null || value === undefined ? '' : value).replace(
    /[&<>"']/g,
    (character) =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[character],
  );

const fmt = {
  n(value, digits = 3) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
    const number = Number(value);
    const magnitude = Math.abs(number);
    if (magnitude !== 0 && (magnitude < 0.001 || magnitude >= 100000)) {
      return number.toExponential(1);
    }
    let text = number.toFixed(digits);
    if (text.includes('.')) text = text.replace(/0+$/, '').replace(/\.$/, '');
    return text === '-0' ? '0' : text;
  },
  ms(value) {
    if (value === null || value === undefined) return '—';
    return value < 10 ? value.toFixed(2) : value.toFixed(1);
  },
  bytes(value) {
    if (!value) return '0 B';
    if (value < 1000) return `${value} B`;
    if (value < 1000 * 1000) return `${(value / 1000).toFixed(0)} kB`;
    if (value < 1000 * 1000 * 1000) return `${(value / (1000 * 1000)).toFixed(0)} MB`;
    return `${(value / (1000 * 1000 * 1000)).toFixed(2)} GB`;
  },
  gb(value) {
    return value ? `${Math.round(value / 1e9)} GB` : '—';
  },
  time(unix) {
    if (!unix) return '';
    return new Date(unix * 1000).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  },
  tokens(labels) {
    return labels && labels.length ? labels.join(' · ') : '—';
  },
};

const STATUS = {
  pass: (text) => `<span class="status pass">${escapeHtml(text)}</span>`,
  fail: (text) => `<span class="status fail">${escapeHtml(text)}</span>`,
  warn: (text) => `<span class="status warn">${escapeHtml(text)}</span>`,
  idle: (text) => `<span class="status idle">${escapeHtml(text)}</span>`,
};

/* ------------------------------------------------------------------ transport */

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  let payload;
  try {
    payload = await response.json();
  } catch (error) {
    throw new Error(`unreadable response (${response.status})`);
  }
  if (!response.ok || payload.ok === false) {
    throw new Error(payload.error || `request failed (${response.status})`);
  }
  return payload;
}

let bannerTimer = null;
function flash(message, tone = '') {
  const banner = $('#banner');
  if (!banner) return;
  banner.textContent = message;
  banner.className = `banner ${tone}`.trim();
  banner.hidden = false;
  if (bannerTimer) clearTimeout(bannerTimer);
  bannerTimer = setTimeout(() => {
    banner.hidden = true;
  }, 5200);
}

/* ---------------------------------------------------------------------- boot */

async function boot() {
  wire();
  try {
    /* Review fixture: ?state=fail renders the real error card without a server fault. */
    if (new URLSearchParams(window.location.search).get('state') === 'fail') {
      throw new Error('workbench API did not answer (review fixture)');
    }
    const payload = await api('/api/state');
    absorb(payload.state);
    render();
    $('#boot').classList.add('is-hidden');
  } catch (error) {
    $('#boot').innerHTML = `
      <div class="boot-card">
        <span class="boot-mark is-static" aria-hidden="true"></span>
        <div>
          <strong>HOOD</strong>
          <p>${escapeHtml(error.message)}</p>
          <p class="hint">The workbench server did not answer. Retry, or restart <span class="mono">cargo run -p wsp-ui</span>.</p>
          <p><button type="button" class="btn" data-action="retry">Retry</button></p>
        </div>
      </div>`;
  }
}

function absorb(state) {
  if (!state) return;
  app.state = state;
  const has = (module, tensor) =>
    state.tensors.some((entry) => entry.module === module && entry.tensor === tensor);

  if (!app.selected || !has(app.selected.module, app.selected.tensor)) {
    const preferred = ['cell.value', 'out.b', 'out.w']
      .map((key) => key.split('.'))
      .find(([module, tensor]) => has(module, tensor));
    const fallback = state.tensors[0];
    app.selected = preferred
      ? { module: preferred[0], tensor: preferred[1] }
      : fallback
        ? { module: fallback.module, tensor: fallback.tensor }
        : null;
  }

  if (!app.draft) app.draft = defaultDraft();
  if (app.selected) {
    app.draft.module = app.selected.module;
    app.draft.tensor = app.selected.tensor;
  }
  if (!state.tables.some((table) => table.name === app.draft.table)) {
    app.draft.table = state.tables[0] ? state.tables[0].name : '';
  }
  if (!state.hooks.some((hook) => hook.id === app.draft.hook)) {
    app.draft.hook = state.hooks[0] ? state.hooks[0].id : '';
  }
  loadValues();
}

/* Every tensor gets a slice and value count that already agree, so the first
   apply is a real edit instead of a shape mismatch. */
function defaultEditFor(tensor) {
  if (!tensor) return { slice: 'all', values: '0.05, -0.05, 0.05, -0.05' };
  const span = Math.max(1, Math.min(4, tensor.numel));
  return {
    slice: `0..${span}`,
    values: Array.from({ length: span }, (_, index) => (index % 2 === 0 ? '0.05' : '-0.05')).join(', '),
  };
}

function defaultDraft() {
  const state = app.state;
  const tensor = selectedTensor() || (state ? state.tensors[0] : null);
  const table = state && state.tables[0] ? state.tables[0] : null;
  const edit = defaultEditFor(tensor);
  return {
    mode: 'set_slice',
    module: tensor ? tensor.module : '',
    tensor: tensor ? tensor.tensor : '',
    slice: edit.slice,
    values: edit.values,
    scale: '1',
    table: table ? table.name : '',
    key: 'heat',
    entry: table
      ? Array.from({ length: table.value_dim }, (_, index) => (index % 2 === 0 ? '0.1' : '-0.1')).join(', ')
      : '',
    hook: state && state.hooks[0] ? state.hooks[0].id : '',
    toggle: 'on',
    prompt: '1 2 3',
  };
}

function selectedTensor() {
  if (!app.state || !app.selected) return null;
  return app.state.tensors.find(
    (entry) => entry.module === app.selected.module && entry.tensor === app.selected.tensor,
  );
}

async function loadValues() {
  const tensor = selectedTensor();
  if (!tensor) {
    app.values = [];
    return;
  }
  const token = ++app.valuesToken;
  const end = Math.min(tensor.numel, 2048);
  try {
    const payload = await api(
      `/api/tensor?module=${encodeURIComponent(tensor.module)}&tensor=${encodeURIComponent(tensor.tensor)}&start=0&end=${end}`,
    );
    if (token !== app.valuesToken) return;
    app.values = payload.values;
    render();
  } catch (error) {
    if (token === app.valuesToken) app.values = [];
  }
}

/* -------------------------------------------------------------------- render */

function render() {
  if (!app.state) return;
  renderChips();
  renderInspector();
  renderEditor();
  renderConsole();
  renderStatusbar();
  $('#version').textContent = `v${app.state.version}`;
  const heatmap = $('#heatmap');
  if (heatmap) paintHeatmap(heatmap, app.values);
  const logits = $('#logit-canvas');
  if (logits) paintLogits(logits, app.state.last_run ? app.state.last_run.logits : []);
}

function chip(text, tone = '') {
  return `<span class="chip ${tone}"><span class="dot"></span>${escapeHtml(text)}</span>`;
}

function renderChips() {
  const state = app.state;
  const gate = (state.telemetry.eval_status || 'ready')
    .replace(/ · v\d+$/, '')
    .replace(/\bprobes\b/g, 'checks')
    .replace(/^committed/, 'saved')
    .replace(/^rolled back/, 'undone');
  const tone = gate.startsWith('rejected') || gate.startsWith('blocked') ? 'warn' : '';
  const device = `${String(state.backend.device).replace(/ · wgpu$/, '')} · ${state.backend.gpu ? 'GPU' : 'CPU'}`;
  $('#chips').innerHTML = `${chip(device, 'accent')}${chip(gate, tone)}`;
}

function stat(label, value) {
  return `<div class="stat"><span class="k">${escapeHtml(label)}</span><span class="v">${escapeHtml(value)}</span></div>`;
}

function renderInspector() {
  const state = app.state;
  const selected = app.selected;
  const selectedKey = selected ? `${selected.module}.${selected.tensor}` : '';
  const tensor = selectedTensor();

  const rows = state.tensors
    .map((entry) => {
      const key = `${entry.module}.${entry.tensor}`;
      return `<button type="button" class="row" data-action="select-tensor" data-module="${escapeHtml(entry.module)}" data-tensor="${escapeHtml(entry.tensor)}" aria-pressed="${key === selectedKey}">
        <span class="name">${escapeHtml(entry.module)}.<span class="dim">${escapeHtml(entry.tensor)}</span></span>
      </button>`;
    })
    .join('');

  const detail = tensor
    ? `<div class="panel tensor-card">
        <div class="panel-head">
          <span class="mono">${escapeHtml(tensor.module)}.${escapeHtml(tensor.tensor)}</span>
          <span class="meta">${escapeHtml(tensor.shape)} · v${tensor.version}</span>
        </div>
        <div class="stat-grid">
          ${stat('min', fmt.n(tensor.min))}
          ${stat('max', fmt.n(tensor.max))}
          ${stat('norm', fmt.n(tensor.l2, 1))}
        </div>
        <div class="canvas-wrap">
          <canvas id="heatmap" aria-label="Weight value heatmap"></canvas>
          <div class="caption"><span id="heatmap-caption">${app.values.length} values</span><span class="legend">teal − · amber +</span></div>
        </div>
      </div>`
    : '<div class="empty">Pick a weight to see its numbers.</div>';

  const tables = state.tables
    .map(
      (table) => `<div class="kv"><span class="mono">${escapeHtml(table.name)}</span><span>${table.total_entries} entries · ${table.value_dim} wide</span></div>`,
    )
    .join('');

  const hooks = state.hooks
    .map(
      (hook) => `<div class="hook" title="${escapeHtml(hook.description)}">
        <div class="hook-main">
          <span class="name">${escapeHtml(hook.id)}</span>
          <span class="meta">${escapeHtml(hook.kind)} · limit ${fmt.n(hook.limit, 2)}</span>
        </div>
        <button type="button" class="switch" role="switch" aria-checked="${hook.enabled}" aria-label="Toggle hook ${escapeHtml(hook.id)}" data-action="toggle-hook" data-hook="${escapeHtml(hook.id)}" data-enabled="${!hook.enabled}"><span></span></button>
      </div>`,
    )
    .join('');

  $('#inspector').innerHTML = `
    <section class="section">
      <div class="section-head"><span class="label">weights</span></div>
      ${detail}
      <div style="height:8px"></div>
      <div class="rows">${rows}</div>
    </section>

    <details class="disclosure" data-disclosure="more" ${app.open.more ? 'open' : ''}>
      <summary>Model, memory &amp; guard hooks</summary>
      <div class="disclosure-body">
        <div class="kv"><span>model</span><span class="mono">${escapeHtml(state.model.name)} · seed ${state.model.seed}</span></div>
        <div class="kv"><span>shape</span><span>${state.model.dim} wide · ${state.model.vocab} tokens</span></div>
        <div class="kv"><span>tolerance</span><span class="mono">±${fmt.n(state.model.tolerance, 2)}</span></div>
        ${tables ? `<div class="sub-label">memory tables</div>${tables}` : ''}
        ${hooks ? `<div class="sub-label">guard hooks</div>${hooks}` : ''}
        <div class="disclosure-actions">
          <button type="button" class="btn ghost" data-action="checkpoint">Save checkpoint</button>
        </div>
      </div>
    </details>`;
}

function modes() {
  const labels = {
    set_slice: 'Replace values',
    add_delta: 'Add values',
    upsert_entry: 'Memory entry',
    toggle_hook: 'Guard hook',
  };
  return Object.entries(labels)
    .map(
      ([value, label]) =>
        `<button type="button" data-action="mode" data-mode="${value}" aria-pressed="${app.draft.mode === value}">${label}</button>`,
    )
    .join('');
}

function sliceForm() {
  const state = app.state;
  const draft = app.draft;
  const modules = [...new Set(state.tensors.map((entry) => entry.module))];
  const moduleOptions = modules
    .map((module) => `<option value="${escapeHtml(module)}" ${module === draft.module ? 'selected' : ''}>${escapeHtml(module)}</option>`)
    .join('');
  const tensorOptions = state.tensors
    .filter((entry) => entry.module === draft.module)
    .map((entry) => `<option value="${escapeHtml(entry.tensor)}" ${entry.tensor === draft.tensor ? 'selected' : ''}>${escapeHtml(entry.tensor)} · ${escapeHtml(entry.shape)}</option>`)
    .join('');
  const scale =
    draft.mode === 'add_delta'
      ? `<label class="field"><span class="label">Scale</span><input id="scale-input" type="text" inputmode="decimal" value="${escapeHtml(draft.scale)}" spellcheck="false"><span class="hint">each number is multiplied by this, then added.</span></label>`
      : '';
  return `
    <div class="field-row">
      <label class="field"><span class="label">Module</span><select id="module-select">${moduleOptions}</select></label>
      <label class="field"><span class="label">Weight</span><select id="tensor-select">${tensorOptions}</select></label>
    </div>
    <label class="field"><span class="label">Slice</span>
      <input id="slice-input" type="text" value="${escapeHtml(draft.slice)}" spellcheck="false" placeholder="0..4">
      <span class="hint">0..4 · rows 0..4 · cell 0,1 · all</span>
    </label>
    <label class="field"><span class="label">${draft.mode === 'add_delta' ? 'Numbers to add' : 'New values'}</span>
      <textarea id="values-input" spellcheck="false">${escapeHtml(draft.values)}</textarea>
      <span class="hint">One number for each slot in the slice.</span>
    </label>
    ${scale}
    <div class="chips-row">
      <button type="button" class="chip-btn" data-action="fill" data-fill="zeros">zeros</button>
      <button type="button" class="chip-btn" data-action="fill" data-fill="ones">ones</button>
      <button type="button" class="chip-btn" data-action="fill" data-fill="small" title="alternating +0.05 / −0.05">±0.05</button>
      <button type="button" class="chip-btn" data-action="fill" data-fill="match" title="copy the current values of this slice">match slice</button>
    </div>`;
}

function entryForm() {
  const state = app.state;
  const draft = app.draft;
  const tables = state.tables
    .map((table) => `<option value="${escapeHtml(table.name)}" ${table.name === draft.table ? 'selected' : ''}>${escapeHtml(table.name)} · ${table.total_entries} entries</option>`)
    .join('');
  const width = (state.tables.find((table) => table.name === draft.table) || {}).value_dim || 0;
  return `
    <label class="field"><span class="label">Table</span><select id="table-select">${tables || '<option value="">no tables</option>'}</select></label>
    <label class="field"><span class="label">Key</span>
      <input id="key-input" type="text" value="${escapeHtml(draft.key)}" spellcheck="false" placeholder="word or id">
      <span class="hint">A word from the vocabulary, or its id.</span>
    </label>
    <label class="field"><span class="label">Value</span>
      <textarea id="entry-input" spellcheck="false">${escapeHtml(draft.entry)}</textarea>
      <span class="hint">Needs exactly ${width} numbers.</span>
    </label>
    <div class="chips-row">
      <button type="button" class="chip-btn" data-action="fill" data-fill="zeros">zeros</button>
      <button type="button" class="chip-btn" data-action="fill" data-fill="small">±0.1</button>
    </div>`;
}

function hookForm() {
  const state = app.state;
  const draft = app.draft;
  const hooks = state.hooks
    .map((hook) => `<option value="${escapeHtml(hook.id)}" ${hook.id === draft.hook ? 'selected' : ''}>${escapeHtml(hook.id)} · ${hook.enabled ? 'on' : 'off'}</option>`)
    .join('');
  return `
    <label class="field"><span class="label">Hook</span><select id="hook-select">${hooks || '<option value="">no hooks</option>'}</select></label>
    <label class="field"><span class="label">State</span>
      <select id="toggle-select">
        <option value="on" ${draft.toggle === 'on' ? 'selected' : ''}>enabled</option>
        <option value="off" ${draft.toggle === 'off' ? 'selected' : ''}>disabled</option>
      </select>
      <span class="hint">Hook edits are checked for finite output only.</span>
    </label>`;
}

function renderEditor() {
  const state = app.state;
  const form =
    app.draft.mode === 'upsert_entry'
      ? entryForm()
      : app.draft.mode === 'toggle_hook'
        ? hookForm()
        : sliceForm();
  const lineage = state.lineage
    .slice(-5)
    .reverse()
    .map(
      (entry) => `<div class="tl-row">
        <span class="tl-v">v${entry.version}</span>
        <span class="tl-label" title="${escapeHtml(entry.label)}">${escapeHtml(entry.label)}</span>
        <span class="tl-meta">${escapeHtml(fmt.time(entry.at))}</span>
      </div>`,
    )
    .join('');

  const note = app.busy
    ? 'Checking every probe…'
    : app.outcome
      ? app.outcome.committed
        ? `Saved as v${app.outcome.version}`
        : app.outcome.eval
          ? 'Rejected — nothing changed'
          : 'Blocked — nothing changed'
      : 'Ready';

  $('#editor').innerHTML = `
    <div class="patch-scroll">
      <section class="section">
        <div class="section-head"><span class="label">edit</span></div>
        <div class="seg" role="group" aria-label="Kind of edit">${modes()}</div>
        ${form}
        <div class="validation" id="validation" role="status" aria-live="polite"></div>
        <details class="disclosure" data-disclosure="json" ${app.open.json ? 'open' : ''}>
          <summary>Patch JSON</summary>
          <pre class="json-preview" data-role="json" aria-label="Canonical patch JSON">—</pre>
        </details>
      </section>

      ${stagedChange()}

      <details class="disclosure" data-disclosure="history" ${app.open.history ? 'open' : ''}>
        <summary>History${state.lineage.length ? ` · ${state.lineage.length}` : ''}</summary>
        <div class="disclosure-body">
          <div class="timeline">${lineage || '<div class="empty">No edits yet. The first one will show up here.</div>'}</div>
        </div>
      </details>
    </div>

    <div class="patch-actions">
      <span class="action-note" id="action-note">${escapeHtml(note)}</span>
      <button type="button" class="btn primary" data-action="apply" ${app.busy ? 'disabled' : ''}>
        ${app.busy ? 'Checking…' : 'Apply &amp; verify'}<kbd>⌘S</kbd>
      </button>
      <button type="button" class="btn" data-action="rollback" ${app.busy ? 'disabled' : ''}>Undo<kbd>⌘Z</kbd></button>
    </div>`;

  updatePreview();
}

function plainOutcome(outcome) {
  if (outcome.committed) return `Saved as v${outcome.version}`;
  const report = outcome.eval;
  if (!report) return outcome.reason || 'The safety guard blocked this edit.';
  const failing = (report.probes || []).filter((probe) => !probe.passed);
  if (!failing.length) return 'Nothing changed.';
  return `${failing
    .map((probe) => `${probe.id} moved ${fmt.n(probe.max_delta, 3)} (limit ${fmt.n(probe.tolerance, 3)})`)
    .join('; ')}. Nothing was saved.`;
}

function labelsFor(ids) {
  return (ids || []).map((id) => {
    const token = app.state.model.tokens[id];
    return token ? token.label : String(id);
  });
}

function promptLabels(probeId) {
  const match = (app.state.probes || []).find((probe) => probe.id === probeId);
  return match ? match.prompt_labels : [];
}

function renderConsole() {
  const state = app.state;
  const safety = state.last_safety;
  const report = state.last_eval;
  const outcome = app.outcome;
  const blocked = Boolean(outcome && !outcome.committed && !outcome.eval);

  const safetyLine = safety
    ? safety.ok
      ? `NaN ${safety.nan_count} · Inf ${safety.inf_count} · magnitude ${fmt.n(safety.max_norm, 1)}`
      : safety.notes.join(' · ') || 'The guard rejected this edit.'
    : 'Nothing to check yet.';

  let verdictTone = 'idle';
  let verdictLabel = 'NOT RUN';
  const gateMeta = blocked
    ? 'stopped before the checks'
    : report
      ? `${report.total - report.failed} of ${report.total} checks passed · ${fmt.ms(report.latency_ms)} ms`
      : `${state.probes.length} checks · tolerance ±${fmt.n(state.model.tolerance, 3)}`;
  if (outcome) {
    verdictTone = outcome.committed ? 'pass' : 'fail';
    verdictLabel = outcome.committed ? 'SAVED' : blocked ? 'BLOCKED' : 'REJECTED';
  } else if (report) {
    verdictTone = report.passed ? 'pass' : 'fail';
    verdictLabel = report.passed ? 'PASSED' : 'REJECTED';
  }
  const verdictChip =
    verdictTone === 'pass'
      ? STATUS.pass(verdictLabel)
      : verdictTone === 'fail'
        ? STATUS.fail(verdictLabel)
        : STATUS.idle(verdictLabel);

  const reason = outcome && !outcome.committed
    ? plainOutcome(outcome)
    : report
      ? report.failed
        ? `${report.failed} of ${report.total} checks moved further than allowed.`
        : ''
      : 'Change a slice, then apply.';

  const checks = report && !blocked
    ? report.probes
        .map(
          (probe) => `<div class="check-row ${probe.passed ? 'ok' : 'bad'}" title="prompt: ${escapeHtml(fmt.tokens(promptLabels(probe.id)))}">
          <div class="check-head">
            <span class="check-name">${escapeHtml(probe.id)}</span>
            <span class="drift ${probe.passed ? 'pass' : 'fail'}">Δ ${fmt.n(probe.max_delta, 3)} / ±${fmt.n(probe.tolerance, 3)}</span>
          </div>
          <div class="check-out">${escapeHtml(fmt.tokens(labelsFor(probe.candidate_tokens)))}</div>
        </div>`,
        )
        .join('')
    : (state.probes || [])
        .map(
          (probe) => `<div class="check-row" title="prompt: ${escapeHtml(fmt.tokens(probe.prompt_labels))}">
          <div class="check-head">
            <span class="check-name">${escapeHtml(probe.id)}</span>
            <span class="drift idle">±${fmt.n(probe.tolerance, 3)}</span>
          </div>
          <div class="check-out">${escapeHtml(fmt.tokens(probe.baseline_labels))}</div>
        </div>`,
        )
        .join('') || '<div class="empty">This model has no checks, so only finiteness is verified.</div>';

  const run = state.last_run;
  const inference = `
    <div class="infer-row">
      <input id="prompt-input" type="text" value="${escapeHtml(app.draft.prompt)}" spellcheck="false" aria-label="Prompt token ids" placeholder="e.g. 1 2 3">
      <button type="button" class="btn" data-action="infer">Run</button>
    </div>
    <p class="hint">Token ids 0–${state.model.vocab - 1}, or tap a word below.</p>
    ${
      run
        ? `<div class="token-row">${run.token_labels.map((label) => `<span class="token out">${escapeHtml(label)}</span>`).join('')}</div>
           <canvas class="spark" id="logit-canvas" aria-label="Next-token logits"></canvas>
           <div class="caption"><span>next-token logits</span><span>${fmt.ms(run.step_ms)} ms</span></div>`
        : ''
    }
    <details class="disclosure" data-disclosure="vocab" ${app.open.vocab ? 'open' : ''}>
      <summary>Vocabulary</summary>
      <div class="token-row" id="token-palette" aria-label="Vocabulary — click to append">${state.model.tokens
        .map((token) => `<button type="button" class="token" data-action="prompt-token" data-id="${token.id}">${escapeHtml(token.label)}</button>`)
        .join('')}</div>
    </details>`;

  $('#console').innerHTML = `
    <section class="section">
      <div class="section-head"><span class="label">safety</span></div>
      <div class="inline-status">
        ${safety ? (safety.ok ? STATUS.pass('OK') : STATUS.fail('BLOCKED')) : STATUS.idle('NO EDIT YET')}
        <span class="inline-note">${escapeHtml(safetyLine)}</span>
      </div>
    </section>
    <section class="section">
      <div class="section-head"><span class="label">result</span></div>
      <div class="panel" role="status" aria-live="polite">
        <div class="verdict">
          ${verdictChip}
          <span class="score">${escapeHtml(gateMeta)}</span>
          ${app.busy ? STATUS.warn('CHECKING…') : ''}
        </div>
        ${reason ? `<p class="reason ${verdictTone === 'fail' ? 'fail' : ''}">${escapeHtml(reason)}</p>` : ''}
      </div>
    </section>
    <section class="section">
      <div class="section-head"><span class="label">checks</span></div>
      ${checks}
    </section>
    <section class="section">
      <div class="section-head"><span class="label">try it</span></div>
      ${inference}
    </section>`;

  const logits = $('#logit-canvas');
  if (logits) paintLogits(logits, run ? run.logits : []);
}

function renderStatusbar() {
  const state = app.state;
  const note = app.busy
    ? 'Checking every probe before saving…'
    : app.outcome
      ? app.outcome.committed
        ? `Saved as v${app.outcome.version}. Undo puts the old weights back.`
        : 'Nothing changed — the edit was discarded automatically.'
      : 'Nothing saves unless every check passes.';
  $('#statusbar').innerHTML = `
    <span class="item status-note">${escapeHtml(note)}</span>
    <span class="grow">
      <span class="item">memory <b>${fmt.bytes(state.memory_bytes)}</b></span>
      <span class="item"><b>⌘S</b> apply</span>
      <span class="item"><b>⌘Z</b> undo</span>
    </span>`;
}

/* ------------------------------------------------------------------ canvases */

function paintHeatmap(canvas, values) {
  const width = canvas.clientWidth || 260;
  const height = canvas.clientHeight || 54;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const context = canvas.getContext('2d');
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!values.length) {
    context.fillStyle = 'rgba(164,169,182,0.4)';
    context.font = '12px ui-monospace, Menlo, monospace';
    context.fillText('no values loaded', 10, height / 2 + 4);
    return;
  }
  const columns = Math.max(8, Math.min(48, Math.ceil(Math.sqrt(values.length * 2))));
  const rows = Math.ceil(values.length / columns);
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  const peak = values.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
  values.forEach((value, index) => {
    const column = index % columns;
    const row = Math.floor(index / columns);
    const intensity = peak === 0 ? 0 : Math.min(1, Math.abs(value) / peak);
    const alpha = peak === 0 ? 0.07 : 0.1 + intensity * 0.8;
    context.fillStyle =
      peak === 0
        ? `rgba(164,169,182,${alpha})`
        : value >= 0
          ? `rgba(217,160,91,${alpha})`
          : `rgba(95,179,179,${alpha})`;
    context.fillRect(
      column * cellWidth + 1,
      row * cellHeight + 1,
      Math.max(1, cellWidth - 2),
      Math.max(1, cellHeight - 2),
    );
  });
}

function paintHistogram(canvas, values) {
  const width = canvas.clientWidth || 240;
  const height = canvas.clientHeight || 38;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const context = canvas.getContext('2d');
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!values.length) {
    context.fillStyle = 'rgba(164,169,182,0.35)';
    context.font = '12px ui-monospace, Menlo, monospace';
    context.fillText('no values loaded', 10, height / 2 + 4);
    return;
  }
  const low = Math.min(...values);
  const high = Math.max(...values);
  const bins = 19;
  const counts = new Array(bins).fill(0);
  const span = high - low || 1;
  values.forEach((value) => {
    const index = Math.min(bins - 1, Math.floor(((value - low) / span) * bins));
    counts[index] += 1;
  });
  const peak = Math.max(...counts) || 1;
  const slot = width / bins;
  counts.forEach((count, index) => {
    const barHeight = Math.max(count > 0 ? 1.5 : 0, (count / peak) * (height - 6));
    const centre = low + ((index + 0.5) / bins) * span;
    context.fillStyle =
      centre < 0 ? 'rgba(95,179,179,0.55)' : 'rgba(217,160,91,0.6)';
    context.fillRect(
      index * slot + 0.5,
      height - barHeight - 3,
      Math.max(1.5, slot - 1.5),
      barHeight,
    );
  });
  context.strokeStyle = 'rgba(164,169,182,0.25)';
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(0, height - 2.5);
  context.lineTo(width, height - 2.5);
  context.stroke();
}

function paintLogits(canvas, logits) {
  const width = canvas.clientWidth || 300;
  const height = canvas.clientHeight || 46;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const context = canvas.getContext('2d');
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!logits.length) {
    context.fillStyle = 'rgba(164,169,182,0.35)';
    context.font = '12px ui-monospace, Menlo, monospace';
    context.fillText('no readout yet', 10, height / 2 + 4);
    return;
  }
  const peak = Math.max(...logits.map((value) => Math.abs(value)), 1e-6);
  const step = logits.length > 1 ? width / (logits.length - 1) : width;
  context.strokeStyle = 'rgba(95,179,179,0.5)';
  context.lineWidth = 1;
  const midpoint = height / 2;
  context.beginPath();
  context.moveTo(0, midpoint);
  context.lineTo(width, midpoint);
  context.stroke();
  context.strokeStyle = '#d9a05b';
  context.lineWidth = 1.5;
  context.beginPath();
  logits.forEach((value, index) => {
    const x = index * step;
    const y = midpoint - (value / peak) * (height / 2 - 4);
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  context.stroke();
}

function paintLatency(canvas, history) {
  const width = canvas.clientWidth || 300;
  const height = canvas.clientHeight || 46;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const context = canvas.getContext('2d');
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!history.length) {
    context.fillStyle = 'rgba(164,169,182,0.35)';
    context.font = '12px ui-monospace, Menlo, monospace';
    context.fillText('no runs yet', 10, height / 2 + 4);
    return;
  }
  const peak = Math.max(...history, 1e-6);
  const slot = Math.min(26, width / history.length);
  history.forEach((value, index) => {
    const barHeight = Math.max(2, (value / peak) * (height - 8));
    context.fillStyle =
      index === history.length - 1 ? '#d9a05b' : 'rgba(217,160,91,0.35)';
    context.fillRect(1 + index * (slot + 3), height - barHeight - 3, Math.max(2, slot), barHeight);
  });
}

/* ------------------------------------------------------------------- patches */

function parseSlice(text) {
  const raw = String(text || 'all').trim().toLowerCase();
  if (raw === '' || raw === 'all' || raw === 'full') return { kind: 'full' };
  let match = raw.match(/^rows?\s+(\d+)\s*\.\.\s*(\d+)$/);
  if (match) return { kind: 'rows', start: Number(match[1]), end: Number(match[2]) };
  match = raw.match(/^(?:range\s+)?(\d+)\s*\.\.\s*(\d+)$/);
  if (match) return { kind: 'range', start: Number(match[1]), end: Number(match[2]) };
  match = raw.match(/^(?:cell\s+)?(\d+)\s*,\s*(\d+)$/);
  if (match) return { kind: 'cell', row: Number(match[1]), col: Number(match[2]) };
  throw new Error('slice syntax: all · rows a..b · a..b · cell r,c');
}

function parseNumbers(text) {
  const cleaned = String(text || '')
    .trim()
    .replace(/^\[/, '')
    .replace(/\]$/, '');
  if (!cleaned) return [];
  return cleaned.split(/[\s,]+/).filter(Boolean).map((piece) => {
    const value = Number(piece);
    if (!Number.isFinite(value)) throw new Error(`"${piece}" is not a finite number`);
    return value;
  });
}

function tokenKey(text) {
  const clean = String(text || '').trim();
  const tokens = app.state.model.tokens;
  const byLabel = tokens.find((token) => token.label === clean);
  if (byLabel) return [byLabel.id];
  const id = Number(clean);
  if (Number.isInteger(id) && id >= 0 && id < app.state.model.vocab) return [id];
  throw new Error(`key must be a token label or an id below ${app.state.model.vocab}`);
}

function sliceRange(tensor, slice) {
  const columns = tensor.dims[1] || 1;
  if (slice.kind === 'full') return { start: 0, end: tensor.numel };
  if (slice.kind === 'rows') return { start: slice.start * columns, end: slice.end * columns };
  if (slice.kind === 'cell') {
    const start = slice.row * columns + slice.col;
    return { start, end: start + 1 };
  }
  return { start: slice.start, end: slice.end };
}

function stagedChange() {
  if (!app.state || !app.draft) return '';
  if (app.draft.mode === 'upsert_entry' || app.draft.mode === 'toggle_hook') return '';
  let op;
  try {
    op = buildOps()[0];
  } catch (error) {
    return '';
  }
  const tensor = app.state.tensors.find(
    (entry) => entry.module === op.addr.module && entry.tensor === op.addr.tensor,
  );
  if (!tensor) return '';
  const range = sliceRange(tensor, op.addr.slice);
  const values = op.op === 'add_delta' ? op.delta : op.values;
  const scale = op.op === 'add_delta' ? op.scale : null;
  const shown = Math.min(values.length, 5);
  const rows = [];
  let pending = 0;
  let unknown = false;
  for (let index = 0; index < shown; index += 1) {
    const slot = range.start + index;
    const before = slot < app.values.length ? app.values[slot] : null;
    const after = before === null ? values[index] : scale === null ? values[index] : before + values[index] * scale;
    if (before === null) unknown = true;
    else if (Math.abs(after - before) > 1e-9) pending += 1;
    rows.push(`<div class="diff-row">
      <span class="idx">${slot}</span>
      <span class="old">${before === null ? '—' : fmt.n(before, 4)}</span>
      <span class="arrow">→</span>
      <span class="new">${fmt.n(after, 4)}</span>
    </div>`);
  }
  if (!unknown && pending === 0 && values.length) {
    return `<section class="section">
      <div class="section-head"><span class="label">what changes</span></div>
      <p class="hint">These values are already saved. Change one to stage an edit.</p>
    </section>`;
  }
  const extra = values.length > shown ? `<div class="diff-more">+${values.length - shown} more values in this slice</div>` : '';
  return `<section class="section">
    <div class="section-head"><span class="label">what changes</span><span class="count">${op.addr.module}.${op.addr.tensor} · ${values.length} values</span></div>
    <div class="diff">${rows.join('')}${extra}</div>
  </section>`;
}

function sliceCount() {
  const tensor = selectedTensor();
  if (!tensor) return 8;
  try {
    const slice = parseSlice(app.draft.slice);
    if (slice.kind === 'full') return Math.min(tensor.numel, 64);
    if (slice.kind === 'rows') return Math.min((slice.end - slice.start) * (tensor.dims[1] || 1), 64);
    if (slice.kind === 'range') return Math.min(slice.end - slice.start, 64);
    return 1;
  } catch (error) {
    return 8;
  }
}

function buildOps() {
  const draft = app.draft;
  if (draft.mode === 'upsert_entry') {
    const table = app.state.tables.find((entry) => entry.name === draft.table);
    if (!table) throw new Error('pick a memory table');
    const values = parseNumbers(draft.entry);
    if (values.length !== table.value_dim) {
      throw new Error(`entry needs exactly ${table.value_dim} values, got ${values.length}`);
    }
    return [
      { op: 'upsert_entry', table: draft.table, key: tokenKey(draft.key), value: values },
    ];
  }
  if (draft.mode === 'toggle_hook') {
    if (!draft.hook) throw new Error('pick a hook');
    return [
      { op: 'toggle_hook', hook_id: draft.hook, enabled: draft.toggle === 'on' },
    ];
  }
  const slice = parseSlice(draft.slice);
  const values = parseNumbers(draft.values);
  if (!values.length) throw new Error('values must list at least one number');
  const tensor = selectedTensor();
  if (tensor) {
    const range = sliceRange(tensor, slice);
    const expected = range.end - range.start;
    if (expected !== values.length) {
      throw new Error(`this slice addresses ${expected} values, got ${values.length}`);
    }
  }
  const addr = { module: draft.module, tensor: draft.tensor, slice, version: 0 };
  if (draft.mode === 'add_delta') {
    const scale = Number(draft.scale);
    if (!Number.isFinite(scale)) throw new Error('scale must be a finite number');
    return [{ op: 'add_delta', addr, delta: values, scale }];
  }
  return [{ op: 'set_slice', addr, values }];
}

function describe(ops) {
  const op = ops[0];
  if (op.op === 'upsert_entry') {
    return `${op.table} · entry for ${op.key.map((byte) => byte.toString(16).padStart(2, '0')).join('')} · ${op.value.length} values`;
  }
  if (op.op === 'toggle_hook') {
    return `${op.hook_id} → ${op.enabled ? 'on' : 'off'} · checked on apply`;
  }
  const address = `${op.addr.module}.${op.addr.tensor}`;
  if (op.op === 'add_delta') {
    return `${address} · ${op.delta.length} values × ${op.scale} · checked on apply`;
  }
  return `${address} · ${op.values.length} values · checked on apply`;
}

function updatePreview() {
  const preview = $('[data-role="json"]');
  const validation = $('#validation');
  if (!preview || !validation) return;
  try {
    const ops = buildOps();
    preview.textContent = JSON.stringify(ops.length === 1 ? ops[0] : ops, null, 2);
    validation.textContent = describe(ops);
    validation.classList.remove('error');
  } catch (error) {
    preview.textContent = '—';
    validation.textContent = error.message;
    validation.classList.add('error');
  }
}

/* ------------------------------------------------------------------- actions */

async function applyPatch() {
  if (app.busy) return;
  let ops;
  try {
    ops = buildOps();
  } catch (error) {
    const validation = $('#validation');
    if (validation) {
      validation.textContent = error.message;
      validation.classList.add('error');
    }
    return;
  }
  app.busy = true;
  render();
  try {
    const payload = await api('/api/apply', {
      method: 'POST',
      body: JSON.stringify({ ops }),
    });
    app.outcome = payload.outcome;
    absorb(payload.state);
    render();
    if (payload.outcome.committed) {
      flash(`Saved as v${payload.outcome.version}`, 'pass');
    } else {
      flash(plainOutcome(payload.outcome), 'fail');
    }
  } catch (error) {
    flash(error.message, 'fail');
  } finally {
    app.busy = false;
    render();
  }
}

async function rollback() {
  if (app.busy) return;
  app.busy = true;
  render();
  try {
    const payload = await api('/api/rollback', { method: 'POST', body: '{}' });
    app.outcome = null;
    absorb(payload.state);
    render();
    flash(`Back to v${payload.rollback.version} — the edit is gone.`, 'pass');
  } catch (error) {
    flash(error.message, 'fail');
  } finally {
    app.busy = false;
    render();
  }
}

async function runInference() {
  if (app.busy) return;
  const prompt = String(app.draft.prompt || '')
    .split(/[\s,]+/)
    .filter(Boolean)
    .map(Number);
  if (!prompt.length || prompt.some((token) => !Number.isInteger(token) || token < 0 || token >= app.state.model.vocab)) {
    flash(`Prompt needs token ids between 0 and ${app.state.model.vocab - 1}`, 'fail');
    return;
  }
  app.busy = true;
  render();
  try {
    const payload = await api('/api/infer', {
      method: 'POST',
      body: JSON.stringify({ prompt }),
    });
    absorb(payload.state);
    render();
    flash(`Ran ${prompt.length} tokens in ${fmt.ms(payload.run.latency_ms)} ms`, 'pass');
  } catch (error) {
    flash(error.message, 'fail');
  } finally {
    app.busy = false;
    render();
  }
}

async function toggleHook(hookId, enabled) {
  if (app.busy) return;
  app.busy = true;
  render();
  try {
    const payload = await api('/api/hooks', {
      method: 'POST',
      body: JSON.stringify({ hook_id: hookId, enabled }),
    });
    app.outcome = payload.outcome;
    absorb(payload.state);
    render();
    if (payload.outcome.committed) {
      flash(`${hookId} → ${enabled ? 'enabled' : 'disabled'} · health gate passed`, 'pass');
    } else {
      flash(payload.outcome.reason || 'Hook change rejected', 'fail');
    }
  } catch (error) {
    flash(error.message, 'fail');
  } finally {
    app.busy = false;
    render();
  }
}

function appendPromptToken(id) {
  const input = $('#prompt-input');
  if (!input) return;
  const tokens = String(input.value || '')
    .split(/[\s,]+/)
    .filter(Boolean);
  if (tokens.length >= 10) return;
  tokens.push(String(id));
  input.value = tokens.join(' ');
  app.draft.prompt = input.value;
}

async function saveCheckpoint() {
  if (app.busy) return;
  app.busy = true;
  render();
  try {
    const payload = await api('/api/checkpoint', { method: 'POST', body: '{}' });
    absorb(payload.state);
    render();
    flash(`Checkpoint written to ${payload.dir}`, 'pass');
  } catch (error) {
    flash(error.message, 'fail');
  } finally {
    app.busy = false;
    render();
  }
}

async function refresh() {
  try {
    const payload = await api('/api/state');
    absorb(payload.state);
    render();
    flash('State refreshed', '');
  } catch (error) {
    flash(error.message, 'fail');
  }
}

/* -------------------------------------------------------------------- events */

function selectTensor(module, tensor) {
  app.selected = { module, tensor };
  app.draft.module = module;
  app.draft.tensor = tensor;
  const edit = defaultEditFor(selectedTensor());
  app.draft.slice = edit.slice;
  app.draft.values = edit.values;
  app.mode = app.draft.mode;
  render();
  loadValues();
}

function onFieldInput(event) {
  const target = event.target;
  if (!target || !target.id) return;
  if (target.id === 'hub-chat-input') {
    hub.draft = target.value;
    return;
  }
  if (!app.draft) return;
  const map = {
    'slice-input': 'slice',
    'values-input': 'values',
    'scale-input': 'scale',
    'key-input': 'key',
    'entry-input': 'entry',
    'prompt-input': 'prompt',
  };
  const key = map[target.id];
  if (!key) return;
  app.draft[key] = target.value;
  if (key !== 'prompt') updatePreview();
}

function onFieldChange(event) {
  const target = event.target;
  if (!target || !target.id || !app.draft) return;
  if (target.id === 'module-select') {
    app.draft.module = target.value;
    const first = app.state.tensors.find((entry) => entry.module === target.value);
    if (first) {
      app.draft.tensor = first.tensor;
      app.selected = { module: first.module, tensor: first.tensor };
      const edit = defaultEditFor(first);
      app.draft.slice = edit.slice;
      app.draft.values = edit.values;
    }
    render();
    loadValues();
    return;
  }
  if (target.id === 'tensor-select') {
    app.draft.tensor = target.value;
    app.selected = { module: app.draft.module, tensor: target.value };
    const edit = defaultEditFor(selectedTensor());
    app.draft.slice = edit.slice;
    app.draft.values = edit.values;
    render();
    loadValues();
    return;
  }
  if (target.id === 'table-select') {
    app.draft.table = target.value;
    render();
    return;
  }
  if (target.id === 'hook-select') {
    app.draft.hook = target.value;
    render();
    return;
  }
  if (target.id === 'toggle-select') {
    app.draft.toggle = target.value;
    updatePreview();
  }
}

function onKeydown(event) {
  if (event.key === 'Escape' && hub.open) {
    event.preventDefault();
    closeModels();
    return;
  }
  if (event.key === 'Enter' && !event.shiftKey && event.target && event.target.id === 'hub-chat-input') {
    event.preventDefault();
    hubSendChat();
    return;
  }
  const modifier = event.metaKey || event.ctrlKey;
  if (!modifier) return;
  const key = event.key.toLowerCase();
  const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement && document.activeElement.tagName);
  if (key === 's') {
    event.preventDefault();
    applyPatch();
    return;
  }
  if (key === 'z' && !typing) {
    event.preventDefault();
    rollback();
  }
}

function fillValues(kind) {
  const count = sliceCount();
  let values;
  if (kind === 'zeros') values = Array.from({ length: count }, () => '0');
  else if (kind === 'ones') values = Array.from({ length: count }, () => '1');
  else values = Array.from({ length: count }, (_, index) => (index % 2 === 0 ? '0.05' : '-0.05'));
  if (app.draft.mode === 'upsert_entry') {
    const table = app.state.tables.find((entry) => entry.name === app.draft.table);
    const width = table ? table.value_dim : count;
    app.draft.entry = Array.from({ length: width }, (_, index) =>
      kind === 'zeros' ? '0' : index % 2 === 0 ? '0.1' : '-0.1',
    ).join(', ');
  } else {
    app.draft.values = values.join(', ');
  }
  render();
}

/* -------------------------------------------------------------- model hub */

const hub = {
  open: false,
  system: null,
  query: '',
  results: [],
  facets: {},
  pending: 0,
  selected: null,
  detail: null,
  detailBusy: false,
  error: '',
  jobs: [],
  models: [],
  loaded: null,
  tab: 'discover',
  messages: [],
  draft: '',
  chatBusy: false,
  chatStopping: false,
  chatController: null,
  loading: null,
  installing: false,
  poll: null,
};

const FIT_LABEL = { fits: 'Runs well', tight: 'Tight fit', 'too-big': 'Too large' };
const FIT_CLASS = { fits: 'pass', tight: 'warn', 'too-big': 'fail' };

function fitBadge(fit) {
  const tone = FIT_CLASS[fit] || 'idle';
  return `<span class="fit-badge ${tone}">${escapeHtml(FIT_LABEL[fit] || fit || 'Unknown')}</span>`;
}

function shortName(id) {
  return String(id || '').split('/').pop().replace(/\.gguf$/, '');
}

function fitRank(fit) {
  return { fits: 0, tight: 1, 'too-big': 2 }[fit] ?? 2;
}

function bestFile(files) {
  return [...(files || [])].sort((a, b) => fitRank(a.fit) - fitRank(b.fit) || a.size - b.size)[0] || null;
}

function count(value) {
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (value >= 1e3) return `${Math.round(value / 1e3)}k`;
  return String(value || 0);
}

async function openModels() {
  hub.open = true;
  $('#library').hidden = false;
  document.body.classList.add('library-open');
  await refreshHub();
  renderModels();
  if (!hub.results.length) searchHub('');
  if (!hub.poll) hub.poll = setInterval(pollHub, 1200);
}

function closeModels() {
  hub.open = false;
  const sheet = $('#library');
  if (sheet) sheet.hidden = true;
  document.body.classList.remove('library-open');
  if (hub.poll) {
    clearInterval(hub.poll);
    hub.poll = null;
  }
}

async function refreshHub() {
  try {
    const [system, library] = await Promise.all([api('/api/hub/system'), api('/api/hub/library')]);
    hub.system = system;
    hub.loaded = system.loaded || null;
    hub.models = library.models || [];
  } catch (error) {
    hub.error = error.message;
  }
}

async function searchHub(query) {
  hub.query = query;
  hub.error = '';
  if (query.includes('/')) {
    hub.selected = query.trim();
    hub.results = [];
    hub.facets = {};
    hub.pending = 0;
    renderModels();
    openRepo(hub.selected);
    return;
  }
  try {
    const payload = await api(`/api/hub/search?q=${encodeURIComponent(query)}`);
    hub.results = payload.results || [];
    hub.pending = hub.results.length;
    renderModels();
    loadFacets();
  } catch (error) {
    hub.error = error.message;
    renderModels();
  }
  const input = $('#hub-query');
  if (input && document.activeElement !== input) input.focus();
}

function loadFacets() {
  const targets = hub.results.filter((result) => !hub.facets[result.id]);
  hub.pending = targets.length;
  renderResultsInto();
  targets.forEach((result) => {
    api(`/api/hub/files?repo=${encodeURIComponent(result.id)}`)
      .then((payload) => {
        hub.facets[result.id] = { best: bestFile(payload.files) };
      })
      .catch(() => {
        hub.facets[result.id] = { error: true };
      })
      .finally(() => {
        hub.pending = Math.max(0, hub.pending - 1);
        if (hub.open && hub.tab === 'discover') renderResultsInto();
      });
  });
}

async function openRepo(repo) {
  hub.selected = repo;
  hub.detail = null;
  hub.detailBusy = true;
  hub.error = '';
  renderModels();
  try {
    hub.detail = await api(`/api/hub/files?repo=${encodeURIComponent(repo)}`);
  } catch (error) {
    hub.error = error.message;
  } finally {
    hub.detailBusy = false;
    renderModels();
  }
}

function runnableResults() {
  return hub.results.filter((result) => {
    const facet = hub.facets[result.id];
    return facet && facet.best && facet.best.fit !== 'too-big';
  });
}

function resultsHtml() {
  const results = runnableResults();
  if (!results.length) {
    if (hub.pending) return '<div class="empty">Checking which of these fit…</div>';
    return `<div class="empty">${hub.query ? 'No runnable GGUF repo matched. Try a broader name, or paste a repo id with its owner.' : 'Type a model name above.'}</div>`;
  }
  return results
    .map((result) => {
      const best = hub.facets[result.id].best;
      return `<button type="button" class="hub-card ${hub.selected === result.id ? 'selected' : ''}" data-action="hub-open" data-repo="${escapeHtml(result.id)}">
        <span class="hub-card-id">${escapeHtml(result.id)}</span>
        <span class="hub-card-meta">${count(result.downloads)} downloads · ${escapeHtml(best.quant)} ${fmt.bytes(best.size)}</span>
        <span class="hub-card-fit">${fitBadge(best.fit)}</span>
      </button>`;
    })
    .join('');
}

function detailHtml() {
  if (hub.detailBusy) return '<div class="empty">Reading the repo…</div>';
  if (!hub.detail) {
    return `<div class="hub-placeholder">
      <h3>Pick a model</h3>
      <p class="hint">Search above, or paste a repo id such as <code>Qwen/Qwen2.5-0.5B-Instruct-GGUF</code>.</p>
      <p class="hint">HOOD lists single-file GGUF repos — the format llama.cpp runs locally — and hides any repo with nothing that fits this Mac's memory.</p>
    </div>`;
  }
  const repo = hub.detail.repo;
  const files = hub.detail.files || [];
  const rows = files.length
    ? files
        .map((file) => {
          const job = hub.jobs.find((entry) => entry.repo === repo.id && entry.file === file.name);
          const downloading = job && job.state === 'running';
          const action = file.downloaded
            ? `<button type="button" class="btn" data-action="hub-load" data-id="${escapeHtml(file.id)}">Load</button>`
            : downloading
              ? `<button type="button" class="chip-btn" data-action="hub-cancel" data-id="${escapeHtml(job.id)}">Cancel</button>`
              : `<button type="button" class="btn primary" data-action="hub-download" data-repo="${escapeHtml(repo.id)}" data-file="${escapeHtml(file.name)}" ${repo.gated ? 'disabled' : ''}>Download</button>`;
          return `<div class="hub-file">
            <span class="hub-file-quant">${escapeHtml(file.quant)}${file.recommended ? ' <em>recommended</em>' : ''}</span>
            <span class="hub-file-size">${fmt.bytes(file.size)}</span>
            ${fitBadge(file.fit)}
            <span class="hub-file-action">${action}</span>
          </div>`;
        })
        .join('')
    : '<div class="empty">This repo has no GGUF files. Try its -GGUF sibling, or paste another repo.</div>';
  return `<div class="hub-repo">
    <div class="hub-repo-head">
      <h3>${escapeHtml(repo.id)}</h3>
                  <span class="hub-repo-meta">${count(repo.downloads)} downloads</span>
    </div>
    ${repo.gated ? '<p class="hub-warn">This repo is gated. Accept its licence on huggingface.co, then download it there or with a token.</p>' : ''}
    <p class="hint">Ordered by size. “Runs well” leaves about 1.5 GB of memory free after the weights; “Tight fit” leaves less.</p>
    <div class="hub-files">${rows}</div>
  </div>`;
}

function jobsHtml() {
  if (!hub.jobs.length) return '';
  return hub.jobs
    .map((job) => {
      const pct = job.total ? Math.min(100, Math.round((job.received / job.total) * 100)) : 0;
      const running = job.state === 'running';
      return `<div class="hub-job ${job.state}">
        <span class="hub-job-name">${escapeHtml(job.repo)} · ${escapeHtml(job.file)}</span>
        <span class="hub-job-state">${running ? `${pct}% · ${fmt.bytes(job.received)} of ${fmt.bytes(job.total)}` : escapeHtml(job.error || job.state)}</span>
        ${running ? `<button type="button" class="chip-btn" data-action="hub-cancel" data-id="${escapeHtml(job.id)}">Cancel</button>` : ''}
        <span class="hub-job-bar"><i style="width:${pct}%"></i></span>
      </div>`;
    })
    .join('');
}

function installedHtml() {
  const cards = hub.models.length
    ? hub.models
        .map(
          (model) => `<div class="hub-model ${model.loaded ? 'is-loaded' : ''}">
          <div class="hub-model-main">
            <span class="hub-model-name">${escapeHtml(model.name)}</span>
            <span class="hub-model-meta">${escapeHtml(model.repo)} · ${escapeHtml(model.quant)} · ${fmt.bytes(model.size)}</span>
          </div>
          ${fitBadge(model.fit)}
          <div class="hub-model-actions">
            ${
              model.loaded
                ? '<button type="button" class="btn" data-action="hub-unload">Unload</button>'
                : `<button type="button" class="btn primary" data-action="hub-load" data-id="${escapeHtml(model.id)}" ${hub.loading ? 'disabled' : ''}>${hub.loading === model.id ? 'Loading…' : 'Load'}</button>`
            }
            <button type="button" class="btn ghost" data-action="hub-export" data-id="${escapeHtml(model.id)}">Save copy</button>
            <button type="button" class="btn ghost" data-action="hub-delete" data-id="${escapeHtml(model.id)}" ${model.loaded ? 'disabled' : ''}>Delete</button>
          </div>
        </div>`,
        )
        .join('')
    : '<div class="empty">Nothing downloaded yet. Pick a model on Discover and download a quant that runs well.</div>';
  return `<section class="hub-column hub-installed-col">
      <h3>Installed on this Mac <span class="hub-count">${hub.models.length}</span></h3>
      <div class="hub-models">${cards}</div>
    </section>
    <section class="hub-column hub-chat-col">${chatHtml()}</section>`;
}

function chatHtml() {
  if (!hub.loaded) {
    return '<div class="hub-placeholder"><h3>Chat</h3><p class="hint">Load a model and it runs on this Mac — no API key, no cloud.</p></div>';
  }
  const messages = hub.messages
    .map((message, index) => {
      const streaming = hub.chatBusy && index === hub.messages.length - 1 && message.role === 'assistant';
      return `<div class="hub-msg ${message.role} ${message.error ? 'error' : ''}${streaming ? ' streaming' : ''}${message.stopped ? ' stopped' : ''}" id="hub-msg-${index}">${escapeHtml(message.content)}${message.stopped ? '<span class="hub-msg-note">stopped</span>' : ''}</div>`;
    })
    .join('');
  return `<div class="hub-chat">
    <div class="hub-chat-head"><h3>${escapeHtml(shortName(hub.loaded.id))}</h3><span>127.0.0.1 · local</span></div>
    <div class="hub-messages" id="hub-messages">
      ${messages || '<p class="hint">Ask it anything. Everything stays on this machine.</p>'}
    </div>
    <form class="hub-chat-form" data-role="hub-chat">
      <textarea id="hub-chat-input" rows="2" placeholder="Message ${escapeHtml(shortName(hub.loaded.id))}…">${escapeHtml(hub.draft)}</textarea>
      <div class="hub-chat-actions">
        ${hub.chatBusy ? `<button class="btn" type="button" data-action="hub-stop" ${hub.chatStopping ? 'disabled' : ''}>${hub.chatStopping ? 'Stopping…' : 'Stop'}</button>` : ''}
        <button class="btn primary" type="submit" ${hub.chatBusy ? 'disabled' : ''}>Send</button>
      </div>
    </form>
  </div>`;
}

function engineHtml() {
  const engine = (hub.system && hub.system.engine) || {};
  if (engine.installed) {
    return `<span class="engine-chip" title="Pinned llama.cpp release ${escapeHtml(engine.build || '')} for Apple Silicon, downloaded from github.com/ggml-org/llama.cpp">llama.cpp ${escapeHtml(engine.build || '')}</span>`;
  }
  return `<button type="button" class="btn" data-action="hub-install" ${hub.installing ? 'disabled' : ''}>${hub.installing ? 'Installing runner…' : 'Install runner'}</button>`;
}

function renderResultsInto() {
  const container = $('#hub-results');
  if (container) container.innerHTML = resultsHtml();
  const countLine = $('#hub-shown');
  if (countLine) countLine.textContent = hub.pending ? `checking ${hub.pending}…` : `${runnableResults().length} runnable`;
}

function renderModels() {
  if (!hub.open) return;
  const system = (hub.system && hub.system.system) || {};
  const systemLine = system.ram_bytes
    ? `${fmt.gb(system.ram_bytes)} RAM · ${fmt.gb(system.free_disk_bytes)} free · ${system.cores} cores`
    : 'reading this Mac…';
  const body =
    hub.tab === 'discover'
      ? `<section class="hub-column hub-results-col">
          <form class="hub-search" data-role="hub-search">
            <input id="hub-query" type="search" placeholder="Search Hugging Face — qwen, llama 3.2, gemma…" value="${escapeHtml(hub.query)}" autocomplete="off">
            <button class="btn" type="submit">Search</button>
          </form>
          <div class="hub-shown" id="hub-shown">${hub.pending ? `checking ${hub.pending}…` : hub.results.length ? `${runnableResults().length} runnable` : ''}</div>
          <div class="hub-results" id="hub-results">${resultsHtml()}</div>
        </section>
        <section class="hub-column hub-detail-col">${detailHtml()}</section>`
      : installedHtml();
  $('#library').innerHTML = `<div class="library-sheet" role="dialog" aria-modal="true" aria-label="Models">
    <header class="library-head">
      <div class="library-title">
        <h2>Models</h2>
        <span class="library-system">${escapeHtml(systemLine)}</span>
      </div>
      <div class="library-head-actions">${engineHtml()}<button type="button" class="icon-btn" data-action="close-models" aria-label="Close models">✕</button></div>
    </header>
    <div class="library-tabs">
      <button type="button" data-action="hub-tab" data-tab="discover" aria-pressed="${hub.tab === 'discover'}">Discover</button>
      <button type="button" data-action="hub-tab" data-tab="installed" aria-pressed="${hub.tab === 'installed'}">Installed <span>${hub.models.length}</span></button>
    </div>
    <div class="library-jobs" id="hub-jobs">${jobsHtml()}</div>
    <div class="library-error-slot">${hub.error ? `<div class="library-error">${escapeHtml(hub.error)}</div>` : ''}</div>
    <div class="library-body ${hub.tab}">${body}</div>
  </div>`;
  const messages = $('#hub-messages');
  if (messages) messages.scrollTop = messages.scrollHeight;
}

async function pollHub() {
  if (!hub.open) return;
  try {
    const payload = await api('/api/hub/jobs');
    const before = hub.jobs.map((job) => `${job.id}:${job.state}`).join('|');
    hub.jobs = payload.jobs || [];
    const after = hub.jobs.map((job) => `${job.id}:${job.state}`).join('|');
    const strip = $('#hub-jobs');
    if (strip) strip.innerHTML = jobsHtml();
    if (before !== after) {
      await refreshHub();
      renderModels();
    }
  } catch (error) {
    // transient; the next poll retries
  }
}

async function hubDownload(repo, file) {
  try {
    await api('/api/hub/download', {
      method: 'POST',
      body: JSON.stringify({ repo, file }),
    });
    await pollHub();
    renderModels();
  } catch (error) {
    hub.error = error.message;
    renderModels();
  }
}

async function hubCancel(id) {
  try {
    await api('/api/hub/cancel', { method: 'POST', body: JSON.stringify({ id }) });
  } catch (error) {
    flash(error.message, 'fail');
  }
}

async function hubInstall() {
  hub.installing = true;
  hub.error = '';
  renderModels();
  try {
    await api('/api/hub/engine/install', { method: 'POST', body: '{}' });
    await refreshHub();
    flash('Runner installed — llama.cpp for Apple Silicon', 'pass');
  } catch (error) {
    hub.error = error.message;
  } finally {
    hub.installing = false;
    renderModels();
  }
}

async function hubLoad(id) {
  if (hub.loading) return;
  if (hub.chatBusy && hub.loaded && hub.loaded.id !== id) hubStopChat();
  hub.loading = id;
  hub.error = '';
  renderModels();
  try {
    const payload = await api('/api/hub/load', { method: 'POST', body: JSON.stringify({ id }) });
    hub.loaded = payload.loaded || null;
    hub.models = payload.models || hub.models;
    hub.tab = 'installed';
    flash(`Loaded ${shortName(id)} — running locally`, 'pass');
  } catch (error) {
    hub.error = error.message;
    flash(error.message, 'fail');
  } finally {
    hub.loading = null;
    renderModels();
  }
}

async function hubUnload() {
  if (hub.chatBusy) hubStopChat();
  try {
    const payload = await api('/api/hub/unload', { method: 'POST', body: '{}' });
    hub.loaded = null;
    hub.models = payload.models || hub.models;
    renderModels();
  } catch (error) {
    flash(error.message, 'fail');
  }
}

async function hubExport(id) {
  try {
    const payload = await api('/api/hub/export', { method: 'POST', body: JSON.stringify({ id }) });
    flash(`Saved a copy to ${payload.path}`, 'pass');
  } catch (error) {
    flash(error.message, 'fail');
  }
}

async function hubDelete(id) {
  const model = hub.models.find((entry) => entry.id === id);
  if (!model) return;
  if (!window.confirm(`Delete ${model.name} (${fmt.bytes(model.size)}) from this Mac?`)) return;
  try {
    const payload = await api('/api/hub/remove', { method: 'POST', body: JSON.stringify({ id }) });
    hub.models = payload.library || [];
    renderModels();
  } catch (error) {
    flash(error.message, 'fail');
  }
}

function streamScroll() {
  const list = $('#hub-messages');
  if (list) list.scrollTop = list.scrollHeight;
}

function hubStopChat() {
  if (!hub.chatBusy || hub.chatStopping) return;
  hub.chatStopping = true;
  // Tell the server to close llama.cpp's connection, then unblock the browser
  // reader. The stream's catch/finally keeps the partial reply and frees Send.
  api('/api/hub/chat/stop', { method: 'POST', body: '{}' }).catch(() => {});
  if (hub.chatController) hub.chatController.abort();
  renderModels();
}

async function hubSendChat() {
  const input = $('#hub-chat-input');
  const text = input ? input.value.trim() : '';
  if (!text || hub.chatBusy || !hub.loaded) return;
  const history = hub.messages
    .filter((message) => message.content && !message.error)
    .slice(-11)
    .map((message) => ({ role: message.role, content: message.content }));
  history.push({ role: 'user', content: text });
  hub.messages.push({ role: 'user', content: text });
  hub.messages.push({ role: 'assistant', content: '' });
  const index = hub.messages.length - 1;
  const controller = new AbortController();
  hub.draft = '';
  hub.chatController = controller;
  hub.chatStopping = false;
  hub.chatBusy = true;
  renderModels();
  let content = '';
  try {
    const response = await fetch('/api/hub/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: history, max_tokens: 512 }),
      signal: controller.signal,
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.error || `the local model refused the request (${response.status})`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
      let split = buffer.indexOf('\n\n');
      while (split !== -1) {
        const event = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        split = buffer.indexOf('\n\n');
        for (const line of event.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          let chunk;
          try {
            chunk = JSON.parse(data);
          } catch {
            continue;
          }
          if (chunk.error) throw new Error(chunk.error);
          const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta && chunk.choices[0].delta.content;
          if (!delta) continue;
          content += delta;
          hub.messages[index].content = content;
          const node = $(`#hub-msg-${index}`);
          if (node) node.textContent = content;
          streamScroll();
        }
      }
    }
    hub.messages[index].content = content || '(empty reply)';
  } catch (error) {
    if (controller.signal.aborted) {
      hub.messages[index].content = content || '(stopped before any tokens)';
      hub.messages[index].stopped = true;
    } else if (content) {
      hub.messages[index].content = content;
    } else {
      hub.messages[index].content = error.message;
      hub.messages[index].error = true;
    }
  } finally {
    if (hub.chatController === controller) hub.chatController = null;
    hub.chatBusy = false;
    hub.chatStopping = false;
    renderModels();
  }
}

let wired = false;

function wire() {
  if (wired) return;
  wired = true;
  document.addEventListener('click', (event) => {
    const trigger = event.target.closest('[data-action]');
    if (!trigger) return;
    const action = trigger.dataset.action;
    if (action === 'select-tensor') {
      selectTensor(trigger.dataset.module, trigger.dataset.tensor);
    } else if (action === 'mode') {
      app.draft.mode = trigger.dataset.mode;
      app.mode = app.draft.mode;
      render();
    } else if (action === 'apply') {
      applyPatch();
    } else if (action === 'rollback') {
      rollback();
    } else if (action === 'infer') {
      runInference();
    } else if (action === 'prompt-token') {
      appendPromptToken(trigger.dataset.id);
    } else if (action === 'toggle-hook') {
      toggleHook(trigger.dataset.hook, trigger.dataset.enabled === 'true');
    } else if (action === 'checkpoint') {
      saveCheckpoint();
    } else if (action === 'retry') {
      boot();
    } else if (action === 'refresh') {
      refresh();
    } else if (action === 'fill') {
      fillValues(trigger.dataset.fill);
    } else if (action === 'open-models') {
      openModels();
    } else if (action === 'close-models') {
      closeModels();
    } else if (action === 'hub-tab') {
      hub.tab = trigger.dataset.tab;
      renderModels();
    } else if (action === 'hub-open') {
      openRepo(trigger.dataset.repo);
    } else if (action === 'hub-download') {
      hubDownload(trigger.dataset.repo, trigger.dataset.file);
    } else if (action === 'hub-cancel') {
      hubCancel(trigger.dataset.id);
    } else if (action === 'hub-install') {
      hubInstall();
    } else if (action === 'hub-load') {
      hubLoad(trigger.dataset.id);
    } else if (action === 'hub-unload') {
      hubUnload();
    } else if (action === 'hub-delete') {
      hubDelete(trigger.dataset.id);
    } else if (action === 'hub-export') {
      hubExport(trigger.dataset.id);
    } else if (action === 'hub-stop') {
      hubStopChat();
    }
  });
  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (!form || !form.dataset || !form.dataset.role) return;
    event.preventDefault();
    if (form.dataset.role === 'hub-search') {
      const input = $('#hub-query');
      searchHub(input ? input.value : '');
    } else if (form.dataset.role === 'hub-chat') {
      hubSendChat();
    }
  });
  document.addEventListener('input', onFieldInput);
  document.addEventListener('change', onFieldChange);
  document.addEventListener('keydown', onKeydown);
}

boot();
