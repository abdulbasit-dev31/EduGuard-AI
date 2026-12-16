// This is the expert version of the screen, always drawn with body.detail set, so .tech parts
// show and .simple-only twins do not. The easy version, the default, is js/easy/batch.js.
//
// 03 Batch CSV: Lab Terminal features F1 (CSV input) and F5 (graceful validation).
//
// One call does the work: POST /predict/batch, multipart {file, models}. The server checks
// the file as a whole first (extension, size, text, table shape, columns) and refuses it
// with a coded JSON error at the first check that fails. A readable file is then checked
// row by row: rows with an error are reported and skipped, valid rows are encoded once and
// the same tensor goes through every chosen model (rows[].fingerprint).
//
// Prepared files come from GET /stress (manifest) and GET /stress/<file>. They are fetched
// as a Blob so that binary test files reach the server byte for byte. The held-out test set
// is written to a CSV in this browser from GET /benchmarks (test_set) and uploaded the same way.
//
// Simple level (default): the answer, the two charts and the rows. Detailed level (body.detail)
// adds what the viva needs: timings, fingerprints, error codes, endpoints, raw JSON, McNemar.
// Every number on screen comes from the upload response, GET /models, GET /schema or GET /benchmarks.
//
// URL: #/batch?file=<stress file | heldout_test_set.csv>&models=sg_fusionnet,resmlp&filter=rejected&row=2

import {
  h, s, mount, append, fmt, icon, tip, bindTip, alertBox, errorAlert, errorTitle, toast, selectCtl, pageHead,
  tag, classBadge, emptyState, skeleton, jsonView, copyText, download, toCsv, debounce, isDetail,
  CLASSES, MODEL_KEYS, MODEL_SHORT, HEX, classColor, classSoft, modelColor, mix,
} from '../dom.js';
import { chartSvg } from '../charts.js';
import { api, ApiError } from '../api.js';
import { store } from '../store.js';

const PREFS = 'eduguard.batch.v1';
const PAGE = 100;
const DEFAULT_MODELS = ['sg_fusionnet', 'resmlp'];
const FEATURED = ['01_valid_uci_semicolon.csv', '02_valid_comma_reordered.csv', '13_excel_eu_decimals.csv'];
const HELDOUT = 'heldout_test_set.csv';
// The upload cap lives in app/main.py (MAX_UPLOAD_BYTES); no GET endpoint reports it, so it is mirrored here.
const MAX_BYTES = 2 * 1024 * 1024;
const MAX_MB = `${MAX_BYTES / 1048576} MB`;
const SEPARATOR = { semicolon: ';', comma: ',', tab: '\t' };
const TITLE = 'Predict a file of students';
const LEDE = 'Upload a CSV of students. Each row is checked; good rows are scored, bad rows are flagged.';

const S = {
  ctx: null, models: [], info: {}, threshold: 0.6, maxRows: 5000, nFields: 36,
  manifest: null, manifestError: null, cases: new Map(), bench: null, benchError: null,
  chosen: [...DEFAULT_MODELS],
  file: null, phase: 'idle', rerun: false, seq: 0, fetchFailed: false,
  result: null, error: null, head: null, showApi: false, fresh: false,
  filter: 'all', focus: null, sort: { key: 'row', dir: 'asc' }, limit: PAGE, open: new Set(),
  pair: null, pending: null, params: null, failed: false, lastKpi: new Map(), mixW: null,
};
const el = { chips: new Map(), cards: new Map(), xtCells: new Map(), segs: new Map() };

// ------------------------------------------------------------------ helpers
const isClass = (v) => CLASSES.includes(v);
const modelName = (k) => (k === 'actual' ? (isDetail() ? 'Target' : 'Actual') : S.info[k]?.name || MODEL_SHORT[k] || k);
const ordered = (keys) => MODEL_KEYS.filter((k) => keys.includes(k)).concat(keys.filter((k) => !MODEL_KEYS.includes(k)));
const sameKeys = (a = [], b = []) => a.length === b.length && a.every((k, i) => k === b[i]);
const caseNumber = (file) => /^\d+/.exec(file || '')?.[0] || '';
const swatch = (color, extra = '') => h(`i.bt-sw${extra}`, { style: { background: color }, 'aria-hidden': 'true' });
const reduceMotion = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
// The plain sentence for the Simple level and the full one for the Detailed level, side by side.
const both = (plain, full) => [h('span.simple-only', plain), h('span.tech', full)];

function listJoin(items) {
  if (items.length < 2) return items.join('');
  return `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

function fmtP(p) {
  if (p == null) return '—';
  if (p < 0.001) return '< 0.001';
  return p < 0.01 ? p.toFixed(3) : p.toFixed(2);
}

function extension(name) {
  const m = /\.[^./\\]+$/.exec(name || '');
  return m ? m[0].toLowerCase() : 'none';
}

function roleLine(k) {
  const m = S.info[k];
  if (!m) return '';
  return `${m.role === 'proposed' ? 'proposed' : 'baseline'} · ${m.lab}`;
}

function asApiError(err) {
  if (err instanceof ApiError) return err;
  return new ApiError({ status: 0, code: 'client_error', message: err?.message || String(err) });
}

function figCaption(fig, plain, full, source) {
  return h('div.caption',
    h('span.simple-only', plain),
    h('span.tech', h('span.fig', `Fig. ${fig}`), full, source && h('div.source', `source: ${source}`)));
}

// GET returning raw bytes. api.js reads every body as text, which would mangle the binary
// stress files (PNG, NUL bytes), so the prepared files are fetched here as a Blob.
async function fetchBlob(path) {
  let response;
  try {
    response = await fetch(path, { cache: 'no-store' });
  } catch {
    throw new ApiError({ status: 0, code: 'network', message: 'The EduGuard server is not reachable. Check that "python app/run.py" is still running, then try again.' });
  }
  if (!response.ok) {
    let body = null;
    try { body = await response.json(); } catch { body = null; }
    const e = (body && body.error) || {};
    throw new ApiError({ status: response.status, code: e.code || 'http_error', message: e.message || `The server answered HTTP ${response.status}.`, issues: e.issues, hint: e.hint, body });
  }
  return response.blob();
}

// The first bytes of a refused file, read locally, so the reason can be seen (PNG signature, NUL bytes, no separator).
async function readHead(blob) {
  if (!blob) return null;
  if (!blob.size) return { kind: 'empty' };
  const bytes = new Uint8Array(await blob.slice(0, 256).arrayBuffer());
  const control = bytes.some((b) => b === 0 || (b < 32 && b !== 9 && b !== 10 && b !== 13));
  if (control) {
    return { kind: 'bytes', text: [...bytes.slice(0, 12)].map((b) => b.toString(16).padStart(2, '0').toUpperCase()).join(' ') };
  }
  const line = new TextDecoder('utf-8').decode(bytes).replace(/^﻿/, '').split(/\r?\n/)[0];
  return { kind: 'line', text: line.length > 118 ? `${line.slice(0, 117)}…` : line };
}

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem(PREFS) || '{}');
    if (Array.isArray(p.models)) {
      const keys = ordered(p.models.filter((k) => S.info[k]));
      if (keys.length) S.chosen = keys;
    }
  } catch { /* ignore */ }
  S.chosen = ordered(S.chosen.filter((k) => S.info[k]));
  if (!S.chosen.length && S.models.length) S.chosen = [S.models[0].key];
}

function savePrefs() {
  try { localStorage.setItem(PREFS, JSON.stringify({ models: S.chosen })); } catch { /* ignore */ }
}

function needBench() {
  if (S.bench) return Promise.resolve(S.bench);
  return store.need('benchmarks').then((b) => { S.bench = b; S.benchError = null; return b; });
}

// ------------------------------------------------------------------ validation path
function stages() {
  return [
    { id: 'upload', label: 'Upload', plain: 'One file reaches the server.', what: 'The request carries one file and stays under the request size cap.', codes: ['no_file', 'payload_too_large'] },
    { id: 'type', label: 'File type', plain: 'The name ends in .csv or .txt.', what: 'The file name ends in .csv or .txt. Anything else is refused before a byte is read.', codes: ['unsupported_file_type'] },
    { id: 'size', label: 'Size', plain: `At most ${MAX_MB}.`, what: `The file is at most ${MAX_MB}.`, codes: ['file_too_large'] },
    { id: 'text', label: 'Text', plain: 'The content is text, not an image, a workbook or random bytes.', what: 'The bytes are text: not empty, not a known binary format such as PNG, PDF or XLSX (recognised from the first bytes), no NUL bytes, decodable as UTF-8 or Windows-1252.', codes: ['empty_file', 'not_csv', 'corrupted_file'] },
    { id: 'table', label: 'Table', plain: `A header line with separators and 1 to ${fmt.int(S.maxRows)} rows.`, what: `The header line has a separator (; , or tab), no column name appears twice, and there are 1 to ${fmt.int(S.maxRows)} data rows.`, codes: ['bad_csv', 'duplicate_field', 'no_rows', 'too_many_rows'] },
    { id: 'columns', label: 'Columns', plain: `All ${S.nFields} student columns are there, in any order.`, what: `All ${S.nFields} UCI fields are present, matched by name in any order and any letter case. Close misspellings get a suggestion; other columns are ignored with a note.`, codes: ['missing_fields'] },
    { id: 'rows', label: 'Row values', plain: 'Every value is checked. A bad row is skipped; the other rows still count.', what: 'Each row on its own: numbers where numbers belong, values inside their legal range, whole numbers for counts and codes. A row with an error is skipped; a row with only warnings is scored.', codes: [] },
    { id: 'models', label: 'Scoring', plain: 'Each good row is scored by every chosen model.', what: 'Valid rows are encoded once with the saved preprocessor, and every chosen model receives the same tensor.', codes: [] },
  ];
}

// Rows whose warnings include a real warning, versus rows that only carry an info note (rare codes).
function warningSplit(R) {
  const flagged = R.rows.filter((r) => r.valid && r.warnings.length);
  const real = flagged.filter((r) => r.warnings.some((w) => w.severity !== 'info')).length;
  return { real, notes: flagged.length - real };
}

function pathModel() {
  const list = stages();
  const f = S.file;
  if (!f) return list.map((st) => ({ ...st, status: 'idle', note: '', short: '' }));
  if (S.phase === 'loading' && !S.rerun) return list.map((st) => ({ ...st, status: 'busy', note: '', short: '' }));
  if (S.phase === 'error') {
    const code = S.error?.code;
    const failAt = S.fetchFailed ? -1 : list.findIndex((st) => st.codes.includes(code));
    return list.map((st, i) => {
      if (failAt < 0) return { ...st, status: 'skip', note: 'not reached', short: '' };
      if (i < failAt) {
        const note = st.id === 'upload' ? fmt.bytes(f.size) : st.id === 'type' ? extension(f.name) : st.id === 'size' ? `under ${MAX_MB}` : 'passed';
        return { ...st, status: 'pass', note, short: '' };
      }
      if (i === failAt) return { ...st, status: 'fail', note: code, short: errorTitle(code) };
      return { ...st, status: 'skip', note: 'not reached', short: '' };
    });
  }
  const R = S.result;
  if (!R) return list.map((st) => ({ ...st, status: 'idle', note: '', short: '' }));
  const sm = R.summary;
  const ignored = R.column_warnings.filter((w) => w.code === 'ignored_field').length;
  const split = warningSplit(R);
  const rowBits = [`${fmt.int(sm.valid)} ok`];
  if (sm.invalid) rowBits.push(`${fmt.int(sm.invalid)} skipped`);
  else if (split.real) rowBits.push(`${fmt.int(split.real)} warned`);
  else if (split.notes) rowBits.push(`${fmt.int(split.notes)} noted`);
  const notes = {
    upload: fmt.bytes(R.file.bytes),
    type: extension(R.file.name),
    size: `under ${MAX_MB}`,
    text: 'no binary bytes',
    table: `${R.file.separator} · ${fmt.plural(R.file.rows, 'row')}`,
    columns: `${S.nFields} matched${R.hasTarget ? ' + Target' : ''}${ignored ? ` + ${ignored} ignored` : ''}`,
    rows: rowBits.join(' · '),
    models: sm.valid ? `${fmt.int(sm.valid)} × ${fmt.plural(R.keys.length, 'model')}` : 'nothing to score',
  };
  const shorts = {
    rows: sm.invalid ? `${fmt.int(sm.valid)} ok · ${fmt.int(sm.invalid)} skipped` : split.real ? `${fmt.int(sm.valid)} ok · ${fmt.int(split.real)} warned` : `${fmt.int(sm.valid)} ok`,
    models: sm.valid ? fmt.plural(R.keys.length, 'model') : 'nothing to score',
  };
  return list.map((st) => {
    let status = 'pass';
    if (st.id === 'rows' && (sm.invalid || split.real)) status = 'warn';
    if (st.id === 'models' && !sm.valid) status = 'skip';
    return { ...st, status, note: notes[st.id], short: shorts[st.id] || '' };
  });
}

function pathView() {
  const steps = pathModel();
  const words = { idle: 'waiting', busy: 'checking', pass: 'passed', fail: 'failed', skip: 'not reached', warn: 'passed with notes' };
  return h('ol.bt-path', { 'aria-label': 'Checks on the file, in order' }, steps.map((st, i) => {
    const said = st.short || st.note;
    const li = h(`li.bt-step.is-${st.status}`, { tabindex: '0', 'aria-label': `Check ${i + 1}, ${st.label}: ${words[st.status]}${said ? `, ${said}` : ''}` },
      h('span.bt-node', st.status === 'pass' ? icon('check', 12) : st.status === 'fail' ? icon('x', 12) : st.status === 'warn' ? h('b', '!') : h('span.bt-node-n', String(i + 1))),
      h('span.bt-step-label', st.label),
      h('span.bt-step-note',
        st.short ? h('span.simple-only', st.short) : null,
        h('span.tech', st.note || ' ')));
    bindTip(li, () => (isDetail()
      ? h('div',
        h('b', `${i + 1}. ${st.label}`),
        h('div', st.what),
        st.codes.length > 0 && h('div.mono', { style: { marginTop: '4px' } }, `refuses with: ${st.codes.join(', ')}`))
      : h('div', h('b', st.label), h('div', st.plain))));
    return li;
  }));
}

// ------------------------------------------------------------------ loading files
function resetView() {
  S.filter = 'all';
  S.focus = null;
  S.sort = { key: 'row', dir: 'asc' };
  S.limit = PAGE;
  S.open = new Set();
  S.pair = null;
  S.head = null;
  S.showApi = false;
}

function useFile(blob, name, origin, caseInfo = null) {
  S.file = { blob, name, size: blob.size, origin, caseInfo };
  resetView();
  run();
}

async function loadCase(file) {
  closeMenu();
  const info = S.cases.get(file) || null;
  const seq = ++S.seq;
  S.file = { blob: null, name: file, size: null, origin: 'stress', caseInfo: info };
  S.phase = 'loading';
  S.rerun = false;
  S.result = null;
  S.error = null;
  S.fetchFailed = false;
  resetView();
  render();
  try {
    const blob = await fetchBlob(`/stress/${encodeURIComponent(file)}`);
    if (seq !== S.seq) return;
    useFile(blob, file, 'stress', info);
  } catch (err) {
    if (seq !== S.seq) return;
    S.error = asApiError(err);
    S.fetchFailed = true;
    S.phase = 'error';
    render();
    syncUrl();
  }
}

async function loadHeldout() {
  closeMenu();
  const seq = ++S.seq;
  S.file = { blob: null, name: HELDOUT, size: null, origin: 'heldout', caseInfo: null };
  S.phase = 'loading';
  S.rerun = false;
  S.result = null;
  S.error = null;
  S.fetchFailed = false;
  resetView();
  render();
  try {
    const b = await needBench();
    if (seq !== S.seq) return;
    const ts = b.test_set;
    const header = [...ts.fields, 'Target'].join(';');
    const lines = ts.records.map((rec, i) => [...rec, ts.actual[i]].join(';'));
    const blob = new Blob([`${header}\n${lines.join('\n')}\n`], { type: 'text/csv' });
    useFile(blob, HELDOUT, 'heldout');
  } catch (err) {
    if (seq !== S.seq) return;
    S.error = asApiError(err);
    S.fetchFailed = true;
    S.phase = 'error';
    render();
  }
}

const rerunSoon = debounce(() => run({ rerun: true }), 380);

async function run({ rerun = false } = {}) {
  const f = S.file;
  if (!f?.blob) return;
  rerunSoon.cancel();
  const seq = ++S.seq;
  const keys = ordered(S.chosen);
  S.phase = 'loading';
  S.rerun = rerun && !!S.result;
  if (!S.rerun) S.result = null;
  S.error = null;
  S.fetchFailed = false;
  render();
  const form = new FormData();
  form.append('file', f.blob, f.name);
  form.append('models', keys.join(','));
  try {
    const resp = await api.upload('/predict/batch', form, { timeout: 120000 });
    if (seq !== S.seq) return;
    S.result = prepare(resp);
    S.phase = 'done';
    S.head = null;
    S.fresh = true;
    if (!S.rerun) S.pair = null;
    applyPending();
  } catch (err) {
    if (seq !== S.seq) return;
    S.error = asApiError(err);
    S.result = null;
    S.phase = 'error';
    S.head = await readHead(f.blob).catch(() => null);
    if (seq !== S.seq) return;
  }
  S.rerun = false;
  render();
  syncUrl();
}

function prepare(resp) {
  const keys = resp.models || [];
  const rows = resp.rows.map((r) => {
    const preds = r.predictions || {};
    const labels = r.valid ? keys.map((k) => preds[k]?.prediction) : [];
    const known = isClass(r.actual);
    return {
      ...r,
      errors: r.errors || [],
      warnings: r.warnings || [],
      known,
      split: r.valid && new Set(labels).size > 1,
      low: r.valid && keys.some((k) => preds[k]?.low_confidence),
      wrong: r.valid && known && keys.some((k) => preds[k]?.prediction !== r.actual),
    };
  });
  const fingerprints = new Map();
  for (const r of rows) if (r.fingerprint) fingerprints.set(r.fingerprint, [...(fingerprints.get(r.fingerprint) || []), r.row]);
  return {
    raw: resp,
    keys,
    rows,
    summary: resp.summary,
    column_warnings: resp.column_warnings || [],
    timing: resp.timing_ms || {},
    file: resp.file,
    server_ms: resp.server_ms,
    roundTrip: resp._roundTripMs,
    hasTarget: resp.rows.some((r) => 'actual' in r),
    labelled: rows.filter((r) => r.valid && r.known),
    fingerprints,
  };
}

function applyPending() {
  const p = S.pending;
  S.pending = null;
  const R = S.result;
  if (!p || !R) return;
  if (p.filter && filterDefs(R).some((d) => d.id === p.filter)) {
    S.filter = p.filter;
    S.focus = null;
  }
  if (p.row) {
    const row = R.rows.find((r) => r.row === p.row);
    if (row) {
      S.open.add(row.row);
      const position = sortRows(R.rows.filter(activeFilter(R).test)).indexOf(row);
      if (position >= S.limit) S.limit = Math.ceil((position + 1) / PAGE) * PAGE;
    }
  }
}

function clearFile() {
  S.seq += 1;
  S.file = null;
  S.result = null;
  S.error = null;
  S.phase = 'idle';
  S.fetchFailed = false;
  resetView();
  render();
  syncUrl();
}

function syncUrl() {
  if (!S.ctx?.isActive()) return;
  const p = new URLSearchParams();
  if (S.file && (S.file.origin === 'stress' || S.file.origin === 'heldout')) p.set('file', S.file.name);
  if (!sameKeys(S.chosen, ordered(DEFAULT_MODELS))) p.set('models', S.chosen.join(','));
  if (S.result && !S.focus && S.filter !== 'all') p.set('filter', S.filter);
  const query = p.toString();
  // Commas stay readable in the address bar (models=sg_fusionnet,resmlp); S.params keeps the encoded
  // form because that is what show() receives from app.js for the same address.
  const target = `#/batch${query ? `?${query.replace(/%2C/gi, ',')}` : ''}`;
  S.params = query;
  if (location.hash !== target) {
    try { history.replaceState(null, '', target); } catch { /* ignore */ }
  }
}

// ------------------------------------------------------------------ intake
function limitsList() {
  return h('div.bt-limits-wrap', { id: 'bt-limits' },
    h('p.bt-limits-plain.simple-only', `CSV or TXT file · up to ${MAX_MB} and ${fmt.int(S.maxRows)} rows · the ${S.nFields} student columns, any order`),
    h('dl.bt-limits.tech',
      h('div', h('dt', 'Format'), h('dd', 'CSV text only (.csv or .txt), separated by ', h('code', ';'), ' ', h('code', ','), ' or tab')),
      h('div', h('dt', 'Limits'), h('dd', `Up to ${MAX_MB} and ${fmt.int(S.maxRows)} rows per file`)),
      h('div', h('dt', 'Columns'), h('dd', `The ${S.nFields} UCI fields, matched by name in any order`)),
      h('div', h('dt', 'Target'), h('dd', 'Optional. When present, each model’s accuracy is scored'))));
}

function buildDrop() {
  const input = h('input.sr-only', { type: 'file', accept: '.csv,.txt,text/csv,text/plain', 'aria-describedby': 'bt-limits' });
  input.addEventListener('change', () => {
    const file = input.files?.[0];
    input.value = '';
    if (file) useFile(file, file.name, 'local');
  });
  el.fileInput = input;
  el.drop = h('label.dropzone.bt-drop',
    input,
    h('span.bt-drop-icon', icon('upload', 28)),
    h('b.bt-drop-idle', 'Drop a CSV file here'),
    h('b.bt-drop-over', 'Release to upload'),
    h('span.bt-drop-sub', 'or click to choose one from this computer'));
  return el.drop;
}

function caseCard(c) {
  const rows = (c.expect?.valid ?? 0) + (c.expect?.invalid ?? 0);
  const b = h('button.bt-case', { type: 'button', 'aria-pressed': 'false', onclick: () => loadCase(c.file) },
    h('span.bt-case-top', h('span.mono', caseNumber(c.file)), h('span', rows ? fmt.plural(rows, 'row') : '')),
    h('span.bt-case-title', c.title),
    h('span.bt-case-file.tech', c.file));
  bindTip(b, () => h('div', h('b', c.title), h('div', c.detail), isDetail() && h('div.mono', { style: { marginTop: '4px' } }, `GET /stress/${c.file}`)));
  el.cards.set(c.file, b);
  return b;
}

function heldoutCard() {
  el.heldNote = h('span', S.bench ? fmt.plural(S.bench.test_rows, 'row') : '…');
  const b = h('button.bt-case.bt-case-held', { type: 'button', 'aria-pressed': 'false', onclick: () => loadHeldout() },
    h('span.bt-case-top', h('span.mono', 'test set'), el.heldNote),
    h('span.bt-case-title', 'Held-out test students'),
    h('span.bt-case-file.tech', 'built here from GET /benchmarks'));
  bindTip(b, () => h('div',
    h('b', 'Held-out test students'),
    h('div', `${S.bench ? `The ${fmt.int(S.bench.test_rows)}` : 'The'} students kept aside from training, with their real outcomes, so accuracy can be checked.`),
    isDetail() && h('div', { style: { marginTop: '4px' } }, 'Written to a CSV in this browser from GET /benchmarks (test_set) and uploaded like any other file.'),
    S.benchError && h('div', { style: { marginTop: '4px' } }, `Not available: ${S.benchError.message}`)));
  el.cards.set(HELDOUT, b);
  return b;
}

function brokenMenu() {
  const cases = (S.manifest?.cases || []).filter((c) => c.kind !== 'valid');
  const groups = [
    { title: 'Refused as a whole file', items: cases.filter((c) => c.kind === 'invalid') },
    { title: 'Read, with bad rows flagged', items: cases.filter((c) => c.kind !== 'invalid') },
  ].filter((g) => g.items.length);
  const outcome = (c) => {
    if (c.expect_status !== 200) return `${c.expect_status} ${c.expect_code}`;
    const e = c.expect || {};
    const bits = [`${e.valid ?? '?'} ok`];
    if (e.invalid) bits.push(`${e.invalid} bad`);
    if (e.warnings) bits.push('warnings');
    return `200 · ${bits.join(', ')}`;
  };
  el.menu = h('div.bt-menu', { role: 'menu', 'aria-label': 'Broken test files', hidden: true },
    groups.map((g) => [
      h('div.bt-menu-group', { role: 'presentation' }, g.title),
      g.items.map((c) => {
        const item = h('button', { type: 'button', role: 'menuitem', 'data-file': c.file, onclick: () => loadCase(c.file) },
          h('span.n', caseNumber(c.file)), h('span.t', c.title), h(`span.x.tech${c.expect_status === 200 ? '.ok' : ''}`, outcome(c)));
        bindTip(item, () => h('div', isDetail() && h('b', c.file), h('div', c.detail)));
        return item;
      }),
    ]));
  el.menuButton = h('button.btn.bt-menu-btn', {
    type: 'button', 'aria-haspopup': 'menu', 'aria-expanded': 'false', disabled: !cases.length,
    onclick: () => (el.menu.hidden ? openMenu() : closeMenu()),
  }, icon('alert', 16), 'Try a broken file', h('span.bt-menu-count', String(cases.length)), icon('chevronDown', 15));
  el.menu.addEventListener('keydown', (e) => {
    const items = [...el.menu.querySelectorAll('[role="menuitem"]')];
    const i = items.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length]?.focus(); }
    if (e.key === 'ArrowUp') { e.preventDefault(); items[(i - 1 + items.length) % items.length]?.focus(); }
    if (e.key === 'Home') { e.preventDefault(); items[0]?.focus(); }
    if (e.key === 'End') { e.preventDefault(); items[items.length - 1]?.focus(); }
    if (e.key === 'Tab') closeMenu(); // focus moves on as usual; the menu does not stay open behind it
  });
  return h('div.bt-menu-wrap', el.menuButton, el.menu);
}

function openMenu() {
  if (!el.menu) return;
  el.menu.hidden = false;
  el.menuButton.setAttribute('aria-expanded', 'true');
  const current = S.file?.name;
  el.menu.querySelectorAll('[role="menuitem"]').forEach((b) => b.classList.toggle('is-current', b.dataset.file === current));
  (el.menu.querySelector('.is-current') || el.menu.querySelector('[role="menuitem"]'))?.focus();
}

function closeMenu({ focus = false } = {}) {
  if (!el.menu || el.menu.hidden) return;
  el.menu.hidden = true;
  el.menuButton.setAttribute('aria-expanded', 'false');
  tip.hide();
  if (focus) el.menuButton.focus();
}

function buildChips() {
  const wrap = h('div.bt-chips', { role: 'group', 'aria-label': 'Models to run' });
  for (const m of S.models) {
    const b = h('button.chip.bt-chip', { type: 'button', 'aria-pressed': 'false', onclick: () => toggleModel(m.key) },
      h('span.bt-mcheck', { style: { '--c': modelColor(m.key) } }, icon('check', 11)), m.name, m.role === 'proposed' && h('span.bt-chip-tag', 'ours'));
    bindTip(b, () => h('div',
      h('b', m.name),
      h('div', isDetail()
        ? `${m.role === 'proposed' ? 'Proposed model' : 'Baseline'} · ${m.lab} · ${fmt.int(m.params)} parameters`
        : m.role === 'proposed' ? 'Our proposed model' : 'Baseline for comparison'),
      m.test_metrics && h('div.mono', isDetail()
        ? `held-out accuracy ${fmt.pct(m.test_metrics.accuracy, 1)} · macro-F1 ${fmt.num(m.test_metrics.macro_f1, 3)}`
        : `test accuracy ${fmt.pct(m.test_metrics.accuracy, 1)}`)));
    el.chips.set(m.key, b);
    wrap.append(b);
  }
  el.allButton = h('button.btn.btn-quiet.btn-sm', { type: 'button', onclick: () => {
    const all = S.models.map((m) => m.key);
    S.chosen = ordered(sameKeys(ordered(S.chosen), ordered(all)) ? DEFAULT_MODELS.filter((k) => S.info[k]) : all);
    if (!S.chosen.length) S.chosen = [all[0]];
    modelsChanged();
  } });
  return wrap;
}

function toggleModel(key) {
  const on = S.chosen.includes(key);
  if (on && S.chosen.length === 1) {
    toast('At least one model has to run.', 'warn');
    return;
  }
  S.chosen = ordered(on ? S.chosen.filter((k) => k !== key) : [...S.chosen, key]);
  modelsChanged();
}

function modelsChanged() {
  savePrefs();
  renderChips();
  // A run in flight was sent with the old model list: start over so the result matches the chips.
  if (S.file?.blob && (S.phase === 'done' || S.phase === 'loading')) rerunSoon();
  else syncUrl();
}

function renderChips() {
  for (const [key, b] of el.chips) b.setAttribute('aria-pressed', String(S.chosen.includes(key)));
  const all = S.models.length;
  if (el.modelCount) el.modelCount.textContent = `${S.chosen.length} of ${all}`;
  if (el.allButton) el.allButton.textContent = S.chosen.length === all ? 'Back to the default pair' : `All ${all}`;
}

function renderIntake() {
  const current = S.file && (S.file.origin === 'stress' || S.file.origin === 'heldout') ? S.file.name : null;
  for (const [file, b] of el.cards) b.setAttribute('aria-pressed', String(file === current));
  if (el.heldNote) {
    el.heldNote.textContent = S.bench ? fmt.plural(S.bench.test_rows, 'row') : S.benchError ? 'unavailable' : '…';
  }
  renderChips();
}

function buildIntake() {
  const featured = FEATURED.map((f) => S.cases.get(f)).filter(Boolean);
  const side = h('div.bt-side',
    h('div.bt-side-head', h('span.micro', 'Or try a sample'), h('span.source.tech', 'GET /stress')),
    S.manifestError
      ? errorAlert(S.manifestError, { title: 'No sample files' })
      : h('div.bt-cases', featured.map(caseCard), heldoutCard()),
    S.manifest && h('div.bt-side-foot', brokenMenu(),
      h('span.bt-side-note.tech', 'Each one shows a different refusal or row-level check.')));
  el.modelCount = h('span.bt-model-count.mono');
  return h('section.panel.bt-intake',
    h('div.bt-intake-grid',
      h('div.bt-drop-col', buildDrop(), limitsList()),
      side),
    h('div.bt-models',
      h('span.micro', 'Models'),
      buildChips(),
      el.modelCount,
      el.allButton,
      h('span.spacer'),
      h('span.bt-models-note.tech', 'Each valid row is encoded once; every chosen model gets the same tensor.')));
}

// ------------------------------------------------------------------ output: file panel
function originLine(f) {
  if (!f) return '';
  if (f.origin === 'stress') {
    return f.caseInfo ? `Sample ${caseNumber(f.name)} · ${f.caseInfo.title}` : both('Sample file', 'Prepared file from GET /stress');
  }
  if (f.origin === 'heldout') {
    const n = S.bench ? `${fmt.int(S.bench.test_rows)} ` : '';
    return both(`${n}held-out test students with their real outcomes`, `${n}held-out test students, written to CSV in this browser from GET /benchmarks`);
  }
  return 'From this computer';
}

function factsLine(R) {
  const ignored = R.column_warnings.filter((w) => w.code === 'ignored_field').length;
  const cols = `${R.file.columns} (${S.nFields} UCI${R.hasTarget ? ' + Target' : ''}${ignored ? ` + ${ignored} ignored` : ''})`;
  const facts = [
    ['size', fmt.bytes(R.file.bytes)],
    ['separator', R.file.separator],
    ['rows', fmt.int(R.file.rows)],
    ['columns', cols],
    ['server', fmt.ms(R.server_ms)],
    roundTrip(R) != null && ['round trip', fmt.ms(roundTrip(R))],
  ].filter(Boolean);
  return h('div.bt-facts.tech', facts.map(([k, v]) => h('span', k, h('b', v))));
}

// The browser-side clock can be frozen (headless virtual time); a round trip shorter than the
// server's own time is impossible, so it is left out rather than shown wrong.
function roundTrip(R) {
  return R.roundTrip != null && R.roundTrip >= (R.server_ms || 0) ? R.roundTrip : null;
}

function timingBlock(R) {
  const t = R.timing || {};
  const parts = [
    { label: 'row checks', v: t.validation ?? 0, color: HEX.rule2 },
    { label: 'encoding', v: t.preprocessing ?? 0, color: HEX.ink4 },
    ...R.keys.map((k) => ({ label: modelName(k), v: t.models?.[k] ?? 0, color: modelColor(k), model: k })),
  ];
  const known = parts.reduce((a, p) => a + p.v, 0);
  const total = Math.max(R.server_ms || 0, known) || 1;
  parts.push({ label: 'CSV parsing and row assembly', v: Math.max(0, total - known), color: HEX.paper3 });
  const bar = h('div.bt-lat', parts.map((p) => h('i', { style: { width: `${(p.v / total) * 100}%`, background: p.color } })));
  bindTip(bar, () => h('div', h('b', `Server time ${fmt.ms(R.server_ms)}`),
    parts.map((p) => h('div.mono', `${p.label}: ${fmt.ms(p.v)} (${fmt.pct(p.v / total, 0)})`)),
    h('div', { style: { marginTop: '4px' } }, `${fmt.ms(R.server_ms / Math.max(1, R.file.rows))} per row${roundTrip(R) != null ? ` · round trip ${fmt.ms(roundTrip(R))}` : ''}`)));
  const largest = [...parts].sort((a, b) => b.v - a.v)[0];
  const forward = R.keys.reduce((a, k) => a + (t.models?.[k] ?? 0), 0);
  return h('div.bt-timing.tech',
    h('div.bt-timing-head',
      h('span.micro', 'Where the server time went'),
      h('span.small.muted', `${fmt.ms(R.server_ms)} in total, ${fmt.ms(R.server_ms / Math.max(1, R.file.rows))} per row. The largest part is ${largest.label} (${fmt.pct(largest.v / total, 0)}); all forward passes together take ${fmt.ms(forward)}.`)),
    bar,
    h('div.bt-lat-legend', parts.map((p) => h('span', h('i', { style: { background: p.color } }), p.label, h('b', fmt.ms(p.v))))));
}

function caseCheck() {
  const f = S.file;
  const c = f?.caseInfo;
  if (!c || S.fetchFailed) return null;
  const e = c.expect || {};
  let expected;
  let received;
  let ok;
  if (S.phase === 'error') {
    const err = S.error;
    expected = c.expect_status === 200 ? 'HTTP 200' : `HTTP ${c.expect_status} ${c.expect_code}`;
    received = `HTTP ${err.status || 'none'} ${err.code}`;
    ok = err.status === c.expect_status && err.code === c.expect_code;
  } else if (S.result) {
    const sm = S.result.summary;
    const bits = (valid, invalid, warn) => [`${valid} valid`, invalid != null ? `${invalid} rejected` : null, warn ? 'warnings' : null].filter(Boolean).join(', ');
    expected = c.expect_status === 200 ? `HTTP 200, ${bits(e.valid ?? '?', e.invalid, e.warnings)}` : `HTTP ${c.expect_status} ${c.expect_code}`;
    received = `HTTP 200, ${bits(sm.valid, sm.invalid, e.warnings ? sm.with_warnings > 0 : false)}`;
    ok = c.expect_status === 200
      && (e.valid == null || e.valid === sm.valid)
      && (e.invalid == null || e.invalid === sm.invalid)
      && (!e.warnings || sm.with_warnings > 0);
  } else {
    return null;
  }
  return h('div.bt-check.tech',
    tag(ok ? 'As designed' : 'Unexpected', ok ? 'ok' : 'warn'),
    h('div',
      h('div', h('b', `Prepared case ${caseNumber(f.name)}. `), c.detail),
      h('div.mono.small', `expected ${expected} · received ${received}`)));
}

function headLine() {
  const head = S.head;
  if (!head) return null;
  const label = head.kind === 'bytes' ? 'First bytes' : head.kind === 'line' ? 'First line' : 'Content';
  return h('div.bt-headline.tech',
    h('span.micro', label),
    head.kind === 'empty' ? h('span', 'The file has 0 bytes.') : h('code', head.text || '(blank)'),
    h('span.source', 'read in this browser'));
}

function apiBlock() {
  const f = S.file;
  const R = S.result;
  const keys = R ? R.keys : ordered(S.chosen);
  const curl = `curl -F "file=@${f.name}" -F "models=${keys.join(',')}" ${location.origin}/predict/batch`;
  let body;
  let note = null;
  if (R) {
    body = { ...R.raw, rows: R.raw.rows.slice(0, 2) };
    if (R.raw.rows.length > 2) note = `rows[] shortened to the first 2 of ${fmt.int(R.raw.rows.length)} for display; the summary and timing are complete.`;
  } else {
    body = S.error?.body ?? null;
  }
  return h('div.bt-api.tech',
    h('div.bt-api-head',
      h('code.bt-curl', curl),
      h('button.btn.btn-sm', { type: 'button', onclick: async () => { if (await copyText(curl)) toast('curl command copied.', 'ok'); } }, icon('copy', 15), 'Copy')),
    note && h('div.small.muted', note),
    jsonView(body, { maxHeight: 320 }));
}

function filePanel() {
  const f = S.file;
  const R = S.result;
  const phase = !f ? 'idle' : S.phase;
  const busy = phase === 'loading';
  const err = phase === 'error' ? S.error : null;
  const kind = err ? 'is-error' : phase === 'done' ? 'is-done' : busy ? 'is-busy' : 'is-idle';

  let status = null;
  const actions = [];
  if (busy) {
    status = h('span.bt-busy', h('span.bt-spin'), S.rerun
      ? `Scoring again with ${fmt.plural(S.chosen.length, 'model')}…`
      : f.blob ? `Checking and scoring with ${fmt.plural(S.chosen.length, 'model')}…` : 'Fetching the file…');
  } else if (err) {
    // status 0 means no HTTP answer at all (server down, timeout): that is not a refusal.
    const word = S.fetchFailed ? 'Not uploaded' : err.status ? 'Refused' : 'No answer';
    status = h('span.bt-verdict.is-bad', icon('error', 16), word, h('span.mono.tech', err.status ? `HTTP ${err.status} · ${err.code}` : err.code));
    if (f.blob) actions.push(h('button.btn.btn-sm', { type: 'button', onclick: () => run() }, icon('refresh', 15), 'Send again'));
  } else if (phase === 'done' && R) {
    status = h('span.bt-verdict.is-ok', icon('ok', 16), 'Accepted');
    actions.push(h('button.btn.btn-quiet.btn-sm', { type: 'button', onclick: () => run({ rerun: true }), title: 'Upload the same file again with the models chosen above', 'aria-label': 'Run again' }, icon('refresh', 15)));
  }
  if (f && (phase === 'done' || err) && !S.fetchFailed) {
    actions.push(h('button.btn.btn-quiet.btn-sm.tech', { type: 'button', 'aria-pressed': String(S.showApi), onclick: () => { S.showApi = !S.showApi; renderOut(); } }, icon('code', 15), 'API'));
  }
  if (f && !busy) actions.push(h('button.btn.btn-quiet.btn-sm', { type: 'button', onclick: clearFile, 'aria-label': 'Clear this file', title: 'Clear' }, icon('x', 15)));

  const line = h('div.bt-file-line',
    h('span.bt-file-icon', icon(err ? 'error' : f ? 'file' : 'upload', 20)),
    h('div.bt-file-main',
      f
        ? [h('div.bt-file-name', f.name), h('div.bt-file-sub', originLine(f))]
        : [h('div.bt-file-name.is-empty', 'No file yet'), h('div.bt-file-sub', both('Pick a sample or drop your own file. These checks run in order:', 'Pick a prepared file or drop your own. The server runs the checks below in this order and stops at the first one that fails.'))],
      phase === 'done' && R ? factsLine(R) : f && f.size != null ? h('div.bt-facts.tech', h('span', 'size', h('b', fmt.bytes(f.size)))) : null),
    h('div.bt-file-side', status, actions.length > 0 && h('div.bt-file-actions', actions)));

  const blocks = [line];
  if (err) {
    const alertActions = [
      h('button.btn.btn-sm', { type: 'button', onclick: () => el.fileInput?.click() }, icon('upload', 15), 'Choose another file'),
      h('a.btn.btn-sm', { href: '/template.csv', download: 'eduguard_template.csv' }, icon('download', 15), 'Download template'),
    ];
    if (S.cases.has(FEATURED[0]) && f.name !== FEATURED[0]) {
      alertActions.push(h('button.btn.btn-sm', { type: 'button', onclick: () => loadCase(FEATURED[0]) }, icon('file', 15), 'Load a valid file'));
    }
    blocks.push(h('div.bt-file-alert', errorAlert(err, {
      title: S.fetchFailed ? (f.origin === 'heldout' ? 'The test set could not be loaded' : 'The sample file could not be fetched') : undefined,
      actions: alertActions,
    })));
  }
  blocks.push(h('div.bt-path-wrap', pathView()));
  if (phase === 'done' && R) blocks.push(timingBlock(R));
  if (err) {
    const headNode = headLine();
    if (headNode) blocks.push(headNode);
  }
  const check = caseCheck();
  if (check) blocks.push(check);
  if (S.showApi && f && (phase === 'done' || err) && !S.fetchFailed) blocks.push(apiBlock());
  return h(`section.panel.bt-file.${kind}`, { 'aria-live': 'polite' }, blocks);
}

// ------------------------------------------------------------------ output: summary
// Numbers that tween from their previous value when a re-run changes them.
const TWEEN = { int: (v) => fmt.int(v), pct: (v) => fmt.pct(v, 1) };

function tv(key, value, kind = 'int') {
  if (value == null) return '—';
  return h('span.bt-tv', { dataset: { tkey: key, to: String(value), kind } }, TWEEN[kind](value));
}

function runTweens(root) {
  const animate = !reduceMotion();
  for (const n of root.querySelectorAll('.bt-tv')) {
    const { tkey, kind } = n.dataset;
    const to = Number(n.dataset.to);
    const from = S.lastKpi.get(tkey);
    S.lastKpi.set(tkey, to);
    if (!animate || from == null || from === to) continue;
    const t0 = performance.now();
    const dur = 560;
    const done = () => { n.textContent = TWEEN[kind](to); };
    const step = (now) => {
      if (!n.isConnected) return;
      const t = Math.min(1, (now - t0) / dur);
      if (t >= 1) { done(); return; }
      n.textContent = TWEEN[kind](from + (to - from) * (1 - (1 - t) ** 3));
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    setTimeout(done, dur + 120); // never leave an in-between value behind
  }
}

function kpiCell({ label, value, note, cls, filter, focus, title }) {
  const body = [h('div.kpi-label', label), h('div.kpi-value', value), note && h('div.kpi-note', note)];
  if (!filter && !focus) return h('div.kpi', { class: cls || null }, body);
  return h('button.kpi.bt-kpi-btn', {
    type: 'button', class: cls || null, title: title || 'Show these rows', 'aria-pressed': 'false',
    dataset: filter ? { kfilter: filter } : { fkey: focus.key },
    onclick: () => (filter ? applyFilter(filter, { scroll: true, toggle: true }) : setFocus(focus)),
  }, body);
}

function benchCheck(R) {
  if (S.file?.origin !== 'heldout' || !S.bench || !R.labelled.length) return null;
  const lines = R.keys.map((k) => {
    const live = R.summary.models[k]?.accuracy;
    const offline = S.bench.models.find((m) => m.key === k)?.metrics?.accuracy;
    return { k, live, offline, same: live != null && offline != null && Math.abs(live - offline) < 5e-5 };
  });
  return { lines, all: lines.every((l) => l.same) };
}

function kpiStrip(R) {
  const sm = R.summary;
  const k = R.keys.length;
  const split = warningSplit(R);
  let warnNote = 'none';
  if (split.real && split.notes) warnNote = `${fmt.int(split.real)} to check, ${fmt.int(split.notes)} minor`;
  else if (split.real) warnNote = 'scored; check them';
  else if (split.notes) warnNote = 'minor notes only; scored';
  const cells = [
    kpiCell({ label: 'Scored', value: tv('valid', sm.valid), note: `of ${fmt.plural(sm.rows, 'row')}` }),
    kpiCell({ label: 'Skipped', value: tv('invalid', sm.invalid), note: sm.invalid ? 'rows with errors' : 'no bad rows', cls: sm.invalid ? 'is-bad' : null, filter: sm.invalid ? 'rejected' : null }),
    kpiCell({ label: 'Warnings', value: tv('warn', sm.with_warnings), note: warnNote, cls: split.real ? 'is-warn' : null, filter: sm.with_warnings ? 'warnings' : null }),
  ];
  if (k > 1) {
    cells.push(kpiCell({
      label: 'Models agree', value: sm.valid ? tv('agree', sm.agreement / sm.valid, 'pct') : '—',
      note: `${fmt.int(sm.agreement)} of ${fmt.plural(sm.valid, 'row')}`,
      filter: R.rows.some((r) => r.split) ? 'disagree' : null, title: 'Show the rows where they disagree',
    }));
  }
  if (!R.labelled.length) {
    const why = !R.hasTarget ? 'the file has no Target column' : sm.valid ? 'Target holds no class names' : 'no row could be scored';
    cells.push(kpiCell({ label: 'Accuracy', value: h('span.bt-na', 'not scored'), note: why }));
  }
  // Two groups that wrap as wholes, so a narrow screen never leaves a hole in the strip.
  const groups = [h('div.bt-kpi-group', { style: { gridTemplateColumns: `repeat(${cells.length}, minmax(0, 1fr))`, flex: `1 1 ${cells.length * 112}px` } }, cells)];
  if (R.labelled.length) {
    const accCells = R.keys.map((key) => {
      const m = sm.models[key];
      const right = R.labelled.filter((r) => r.predictions[key].prediction === r.actual).length;
      const name = modelName(key);
      return kpiCell({
        label: h('span.bt-kpi-model', swatch(modelColor(key)), h('span', name)),
        value: tv(`acc:${key}`, m.accuracy, 'pct'),
        note: `${fmt.int(right)} of ${fmt.int(m.scored_rows)} right`,
        cls: S.info[key]?.role === 'proposed' ? 'is-ours' : null,
        focus: { key: `acc:${key}`, label: `${name} wrong`, test: (r) => r.valid && r.known && r.predictions[key].prediction !== r.actual },
        title: `Show the rows ${name} gets wrong`,
      });
    });
    const bc = benchCheck(R);
    groups.push(h('div.bt-kpi-group.is-acc', { style: { gridTemplateColumns: `repeat(${k}, minmax(0, 1fr))`, flex: `1 1 ${k * 112}px` } },
      h('div.bt-kpi-cap',
        h('span', both('Accuracy: share of students predicted right', `Accuracy against the Target column · ${fmt.plural(R.labelled.length, 'labelled row')}`)),
        bc && h(`span.bt-bench.${bc.all ? 'is-ok' : 'is-warn'}`, icon(bc.all ? 'check' : 'alert', 13), bc.all ? 'same as the offline test' : 'differs from the offline test')),
      accCells));
  }
  return h('div.bt-kpis', groups);
}

function notesBlock(R) {
  const items = [];
  const sm = R.summary;
  if (sm.invalid) {
    // F5: what is wrong, in which rows and columns, and how to fix it.
    const issues = R.rows.filter((r) => !r.valid).flatMap((r) => r.errors.map((e) => ({ row: r.row, field: e.field, code: e.code, message: e.message })));
    items.push(alertBox({
      kind: 'warn',
      title: `${fmt.plural(sm.invalid, 'row')} skipped`,
      message: `${sm.invalid === 1 ? 'This row has' : 'These rows have'} values that cannot be used. Fix the cells listed here and upload the file again${sm.valid ? `; ${sm.valid === 1 ? 'the other row was' : `the other ${fmt.int(sm.valid)} rows were`} scored` : ''}.`,
      issues,
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => applyFilter('rejected', { scroll: true }) }, icon('search', 15), 'Show skipped rows')],
    }));
  }
  if (R.column_warnings.length) {
    const ignored = R.column_warnings.filter((w) => w.code === 'ignored_field');
    items.push(alertBox({
      kind: 'info',
      title: ignored.length === R.column_warnings.length ? `${fmt.plural(ignored.length, 'column')} ignored` : 'Notes on the columns',
      message: `These headers are not student columns, so they were left out. All ${S.nFields} required columns were found.`,
      issues: R.column_warnings,
    }));
  }
  const bc = benchCheck(R);
  if (bc) {
    const box = alertBox({
      kind: bc.all ? 'ok' : 'warn',
      title: bc.all ? 'Same accuracy as the offline benchmark' : 'Accuracy differs from the offline benchmark',
      message: `${bc.all ? `The served models score these ${fmt.int(R.labelled.length)} held-out rows exactly as the evaluation script did` : 'Live and offline numbers'}: ${bc.lines.map((l) => `${modelName(l.k)} ${fmt.pct(l.live, 2)} (benchmark ${fmt.pct(l.offline, 2)})`).join(', ')}.`,
      meta: 'live: POST /predict/batch summary.models[*].accuracy · offline: GET /benchmarks models[*].metrics.accuracy',
    });
    // A match is the expected case: its numbers are viva material. A mismatch is shown at every level.
    if (bc.all) box.classList.add('tech');
    items.push(box);
  }
  return items.length ? h('div.bt-notes', items) : null;
}

// ------------------------------------------------------------------ Fig. 1: outcome mix per model
function hlClass(c) {
  const svg = el.mixSvg;
  if (!svg) return;
  if (c) svg.dataset.hl = c;
  else delete svg.dataset.hl;
}

function activate(node, fn) {
  node.addEventListener('click', fn);
  node.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fn(); } });
}

// The drawing's width in user units follows the panel (at most 1.12 px per unit), so the
// labels stay near their design size from 1280 to 1920 px instead of growing with the panel.
const MIX_MIN_W = 470;

function mixWidth() {
  const body = el.figOne?.querySelector('.panel-body');
  if (!body || !body.clientWidth) return S.mixW || MIX_MIN_W;
  const cs = getComputedStyle(body);
  const inner = body.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  return Math.max(MIX_MIN_W, Math.round(inner / 1.12));
}

function fitMix({ animate = false } = {}) {
  if (!S.result || !el.mixSvg || !el.mixSvg.isConnected) return;
  const W = mixWidth();
  if (W === S.mixW && Number(el.mixSvg.dataset.w) === W) return;
  S.mixW = W;
  const old = el.mixSvg;
  const next = mixFigure(S.result, { animate, W });
  old.replaceWith(next);
  syncMarks();
}

function observeMix() {
  if (!('ResizeObserver' in window)) return;
  if (!el.ro) el.ro = new ResizeObserver(debounce(() => fitMix(), 120));
  el.ro.disconnect();
  const body = el.figOne?.querySelector('.panel-body');
  if (body) el.ro.observe(body);
}

function mixFigure(R, { animate = true, W = S.mixW || MIX_MIN_W } = {}) {
  const detail = isDetail();
  const sm = R.summary;
  const data = [];
  if (R.labelled.length) {
    const counts = Object.fromEntries(CLASSES.map((c) => [c, 0]));
    R.labelled.forEach((r) => { counts[r.actual] += 1; });
    data.push({ id: 'actual', label: detail ? 'Target column' : 'Actual outcome', sub: 'actual outcome', counts, total: R.labelled.length });
  }
  for (const k of R.keys) {
    const m = sm.models[k];
    data.push({ id: k, label: modelName(k), sub: roleLine(k), counts: m.counts, total: sm.valid, low: m.low_confidence, acc: m.accuracy, scored: m.scored_rows });
  }
  // At least 470 user units: the panel is about 467 px wide at 1280, so 11.5-unit text stays above 10.5 px.
  // Simple level: bars only, wider; Detailed adds the role line, low-confidence and accuracy columns.
  const top = detail ? 26 : 6;
  const rowH = detail ? 37 : 32;
  const barH = 18;
  const x0 = detail ? 134 : 118;
  const x1 = detail ? W - 140 : W - 8;
  const cLow = W - 78;
  const cAcc = W - 6;
  const H = top + data.length * rowH + 22;
  const X = (t) => x0 + t * (x1 - x0);
  el.segs = new Map();
  const svg = chartSvg(W, H, { label: 'Predicted outcome per model', cls: `bt-mix${animate && !reduceMotion() ? ' is-anim' : ''}` });
  svg.dataset.w = String(W);
  el.mixSvg = svg;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  append(svg,
    detail && [
      s('text.bt-colhead', { x: x0, y: 12 }, 'share of scored rows'),
      s('text.bt-colhead', { x: cLow, y: 12, 'text-anchor': 'end' }, 'low conf.'),
      s('text.bt-colhead', { x: cAcc, y: 12, 'text-anchor': 'end' }, R.labelled.length ? 'accuracy' : ''),
    ],
    s('g.grid', ticks.map((t) => s('line', { x1: X(t), x2: X(t), y1: top - 4, y2: top + data.length * rowH - 8 }))),
    s('g.axis', ticks.map((t) => s('text', { x: X(t), y: H - 5, 'text-anchor': 'middle' }, `${t * 100}%`))));

  data.forEach((d, i) => {
    const y = top + i * rowH;
    const barY = y + 2;
    const mid = barY + barH / 2;
    const isActual = d.id === 'actual';
    const proposed = S.info[d.id]?.role === 'proposed';
    append(svg,
      s(`text.bt-rowlabel${proposed ? '.is-ours' : ''}`, { x: x0 - 16, y: detail ? mid - 1 : mid + 0.5, 'text-anchor': 'end', 'dominant-baseline': detail ? null : 'middle' }, d.label),
      detail && s('text.bt-rowsub', { x: x0 - 16, y: mid + 12, 'text-anchor': 'end' }, d.sub),
      isActual
        ? s('rect', { x: x0 - 11, y: mid - 4, width: 7, height: 7, rx: 1, fill: HEX.card, stroke: HEX.ink2, 'stroke-width': 1.2 })
        : s('rect', { x: x0 - 11, y: mid - 4, width: 7, height: 7, rx: 1, fill: modelColor(d.id) }));
    const bar = s('g.bt-bar', { style: { animationDelay: `${i * 55}ms` } });
    let acc = 0;
    CLASSES.forEach((c) => {
      const v = d.counts[c] || 0;
      const share = d.total ? v / d.total : 0;
      if (v > 0) {
        const xa = X(acc);
        const xb = X(acc + share);
        const fkey = `seg:${d.id}:${c}`;
        const title = isActual ? `${modelName('actual')} = ${c}` : `${d.label} predicts ${c}`;
        const seg = s(`g.bt-seg.k-${c}`, { tabindex: '0', role: 'button', 'aria-pressed': 'false', 'aria-label': `${title}: ${v} of ${d.total} rows. Show these rows.`, dataset: { fkey } },
          s('rect', {
            x: xa, y: barY, width: Math.max(0.8, xb - xa - 0.8), height: barH, rx: 1.5,
            fill: isActual ? classSoft(c) : classColor(c), stroke: isActual ? classColor(c) : 'none', 'stroke-width': isActual ? 1.2 : 0,
          }),
          xb - xa >= 26 && s('text.bt-segn', { x: (xa + xb) / 2, y: mid + 0.5, 'text-anchor': 'middle', 'dominant-baseline': 'middle', style: { fill: isActual ? classColor(c) : HEX.card } }, fmt.int(v)));
        bindTip(seg, () => {
          const lines = [h('b', title), h('div.mono', `${fmt.int(v)} of ${fmt.int(d.total)} ${isDetail() ? 'rows' : 'students'} (${fmt.pct(share, 1)})`)];
          if (isDetail() && !isActual) {
            const rows = R.rows.filter((r) => r.valid && r.predictions[d.id].prediction === c);
            const lowHere = rows.filter((r) => r.predictions[d.id].low_confidence).length;
            lines.push(h('div', `${fmt.int(lowHere)} below the ${S.threshold.toFixed(2)} confidence threshold`));
            if (R.labelled.length) {
              const right = rows.filter((r) => r.known && r.actual === c).length;
              lines.push(h('div', `${fmt.int(right)} are really ${c} (precision ${fmt.pct(v ? right / v : null, 1)})`));
            }
          }
          return h('div', lines);
        });
        seg.addEventListener('pointerenter', () => hlClass(c));
        seg.addEventListener('pointerleave', () => hlClass(null));
        seg.addEventListener('focus', () => hlClass(c));
        seg.addEventListener('blur', () => hlClass(null));
        activate(seg, () => setFocus({
          key: fkey,
          label: title,
          test: (r) => r.valid && (isActual ? r.actual === c : r.predictions[d.id].prediction === c),
        }));
        el.segs.set(`${d.id}|${c}`, seg);
        bar.append(seg);
      }
      acc += share;
    });
    svg.append(bar);
    if (!isActual && detail) {
      const lowKey = `low:${d.id}`;
      const low = s('g.bt-stat', { tabindex: '0', role: 'button', 'aria-pressed': 'false', 'aria-label': `${d.label}: ${d.low} low-confidence rows. Show them.`, dataset: { fkey: lowKey } },
        s('rect', { x: cLow - 46, y: barY - 1, width: 50, height: barH + 2, fill: 'transparent' }),
        s('text.bt-num', { x: cLow, y: mid + 0.5, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, fmt.int(d.low)));
      bindTip(low, () => h('div', h('b', `${d.label}: low confidence`), h('div', `${fmt.int(d.low)} of ${fmt.int(d.total)} rows have a top probability below ${S.threshold.toFixed(2)}.`)));
      activate(low, () => setFocus({ key: lowKey, label: `${d.label}: low confidence`, test: (r) => r.valid && r.predictions[d.id].low_confidence }));
      svg.append(low);
      if (R.labelled.length) {
        const accKey = `acc:${d.id}`;
        const accNode = s('g.bt-stat', { tabindex: '0', role: 'button', 'aria-pressed': 'false', 'aria-label': `${d.label}: accuracy ${fmt.pct(d.acc, 1)}. Show its wrong rows.`, dataset: { fkey: accKey } },
          s('rect', { x: cAcc - 56, y: barY - 1, width: 60, height: barH + 2, fill: 'transparent' }),
          s('text.bt-num.is-acc', { x: cAcc, y: mid + 0.5, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, fmt.pct(d.acc, 1)));
        const correct = Math.round((d.acc || 0) * d.scored);
        bindTip(accNode, () => h('div', h('b', `${d.label}: accuracy`), h('div.mono', `${fmt.int(correct)} of ${fmt.int(d.scored)} labelled rows right`)));
        activate(accNode, () => setFocus({ key: accKey, label: `${d.label} wrong`, test: (r) => r.valid && r.known && r.predictions[d.id].prediction !== r.actual }));
        svg.append(accNode);
      }
    }
    if (isActual) {
      svg.append(s('line', { x1: 4, x2: W - 2, y1: y + rowH - 6, y2: y + rowH - 6, stroke: HEX.rule2, 'stroke-dasharray': '2 3' }));
    }
  });
  return svg;
}

function mixPlain(R) {
  const sm = R.summary;
  const drop = R.keys.map((k) => sm.models[k].counts.Dropout);
  const lo = Math.min(...drop);
  const hi = Math.max(...drop);
  const range = lo === hi ? fmt.int(lo) : `${fmt.int(lo)} to ${fmt.int(hi)}`;
  if (R.labelled.length) {
    const t = R.labelled.filter((r) => r.actual === 'Dropout').length;
    return R.keys.length === 1
      ? `${modelName(R.keys[0])} predicts ${fmt.int(lo)} dropouts; the file really has ${fmt.int(t)}.`
      : `The file really has ${fmt.int(t)} dropouts; the models predict ${range}.`;
  }
  return R.keys.length === 1
    ? `${modelName(R.keys[0])} predicts ${fmt.int(lo)} dropouts among ${fmt.plural(sm.valid, 'student')}.`
    : `The models predict ${range} dropouts among ${fmt.plural(sm.valid, 'student')}.`;
}

function mixTakeaway(R) {
  const sm = R.summary;
  const n = sm.valid;
  const parts = [];
  if (R.keys.length === 1) {
    parts.push(`${modelName(R.keys[0])} predicts Dropout for ${fmt.int(sm.models[R.keys[0]].counts.Dropout)} of ${fmt.plural(n, 'scored row')}`);
  } else {
    parts.push(`Rows predicted Dropout: ${listJoin(R.keys.map((k) => `${modelName(k)} ${fmt.int(sm.models[k].counts.Dropout)}`))}, out of ${fmt.int(n)} scored`);
  }
  if (R.labelled.length) {
    const t = R.labelled.filter((r) => r.actual === 'Dropout').length;
    parts[0] += `; the Target column has ${fmt.int(t)}${R.labelled.length !== n ? ` among ${fmt.int(R.labelled.length)} labelled rows` : ''}`;
  }
  let text = `${parts[0]}.`;
  if (R.labelled.length) {
    const accs = R.keys.map((k) => ({ k, a: sm.models[k].accuracy ?? 0 }));
    const best = Math.max(...accs.map((x) => x.a));
    const top = accs.filter((x) => Math.abs(x.a - best) < 1e-9).map((x) => modelName(x.k));
    if (R.keys.length === 1) text += ` Accuracy against the Target column: ${fmt.pct(best, 1)}.`;
    else if (top.length === R.keys.length) text += ` ${R.keys.length === 2 ? 'Both models have' : `All ${R.keys.length} models have`} the same accuracy here (${fmt.pct(best, 1)}).`;
    else text += ` Highest accuracy here: ${listJoin(top)} (${fmt.pct(best, 1)}); Table 1 tests whether the gaps are larger than noise.`;
    if (R.labelled.length < 30) text += ` With only ${fmt.plural(R.labelled.length, 'labelled row')}, accuracy says little about the models.`;
  } else {
    text += ' The file has no Target column, so no accuracy can be computed.';
  }
  return text;
}

function figOnePanel(R, opts) {
  const legendNode = h('div.legend.bt-legend',
    CLASSES.map((c) => h('span', {
      onpointerenter: () => hlClass(c), onpointerleave: () => hlClass(null),
    }, h('i', { style: { background: classColor(c) } }), c)),
    R.labelled.length > 0 && h('span.tech', h('i.bt-outline'), 'outlined bar: Target column'));
  return h('section.panel.bt-fig',
    h('header.panel-head', h('div', h('h3.panel-title', 'Predicted outcomes'),
      h('div.panel-sub', both('Students per outcome, for each model', 'How each model splits the scored rows into the three outcomes')))),
    h('div.panel-body',
      mixFigure(R, opts),
      legendNode,
      h('p.bt-take', both(mixPlain(R), mixTakeaway(R))),
      figCaption(1, 'Click a coloured segment to list those students below.',
        `Predicted class shares over the ${fmt.plural(R.summary.valid, 'scored row')}. Click a segment, a low-confidence count or an accuracy to list those rows below.`,
        'POST /predict/batch · summary.models[*].counts, low_confidence, accuracy')));
}

// ------------------------------------------------------------------ Fig. 2: cross-tabulation
function axisOptions(R) {
  const opts = R.keys.map((k) => ({ value: k, label: modelName(k) }));
  if (R.labelled.length) opts.push({ value: 'actual', label: isDetail() ? 'Target (actual)' : 'Actual outcome' });
  return opts;
}

function ensurePair(R) {
  const values = axisOptions(R).map((o) => o.value);
  if (S.pair && values.includes(S.pair[0]) && values.includes(S.pair[1]) && S.pair[0] !== S.pair[1]) return true;
  if (R.keys.length >= 2) S.pair = [R.keys[0], R.keys[1]];
  else if (R.labelled.length) S.pair = ['actual', R.keys[0]];
  else S.pair = null;
  return !!S.pair;
}

function axisValue(r, axis) {
  return axis === 'actual' ? r.actual : r.predictions[axis].prediction;
}

function largestOffDiagonal(M) {
  let best = null;
  M.forEach((row, i) => row.forEach((v, j) => {
    if (i !== j && v > 0 && (!best || v > best[2])) best = [i, j, v];
  }));
  return best;
}

function crossFigure(R) {
  el.xtCells = new Map();
  const [a, b] = S.pair;
  const pool = a === 'actual' || b === 'actual' ? R.labelled : R.rows.filter((r) => r.valid);
  const M = CLASSES.map(() => CLASSES.map(() => 0));
  for (const r of pool) {
    const i = CLASSES.indexOf(axisValue(r, a));
    const j = CLASSES.indexOf(axisValue(r, b));
    if (i >= 0 && j >= 0) M[i][j] += 1;
  }
  const n = pool.length;
  const max = Math.max(1, ...M.flat());
  const rowTot = M.map((row) => row.reduce((x, y) => x + y, 0));
  const colTot = CLASSES.map((_, j) => M.reduce((x, row) => x + row[j], 0));
  const diag = M.reduce((x, row, i) => x + row[i], 0);
  const grid = h('div.bt-xt', { role: 'group', 'aria-label': `${modelName(a)} by ${modelName(b)}` },
    h('div.bt-xt-corner', h('span', `${modelName(a)} ↓`)),
    h('div.bt-xt-axis', `${modelName(b)} →`),
    h('div.bt-xt-blank'),
    CLASSES.map((c) => h(`div.bt-xt-ch.c-${c}`, c)),
    h('div.bt-xt-ch.is-tot', 'total'));
  CLASSES.forEach((ca, i) => {
    append(grid, h(`div.bt-xt-rh.c-${ca}`, ca));
    CLASSES.forEach((cb, j) => {
      const v = M[i][j];
      // A light ramp: the busiest cell is mid-navy, never a solid block.
      const w = v ? 0.07 + 0.6 * (v / max) : 0;
      const fkey = `xt:${a}:${b}:${i}-${j}`;
      const cell = h('button.bt-xt-cell', {
        type: 'button', class: i === j ? 'is-diag' : null, disabled: v === 0, 'aria-pressed': 'false', dataset: { fkey },
        style: { background: v ? mix(HEX.card, HEX.accent, w) : HEX.card, color: w > 0.42 ? HEX.card : HEX.ink, animationDelay: `${(i * 3 + j) * 25}ms` },
        'aria-label': `${modelName(a)} ${ca}, ${modelName(b)} ${cb}: ${v} rows. Show them.`,
        onclick: () => setFocus({
          key: fkey,
          label: `${modelName(a)} ${ca} · ${modelName(b)} ${cb}`,
          test: (r) => r.valid && (a !== 'actual' || r.known) && (b !== 'actual' || r.known) && axisValue(r, a) === ca && axisValue(r, b) === cb,
        }),
      }, h('b', fmt.int(v)), v > 0 && h('small.tech', fmt.pct(v / n, 1)));
      bindTip(cell, () => h('div',
        h('b', `${modelName(a)} ${ca}, ${modelName(b)} ${cb}`),
        h('div.mono', `${fmt.int(v)} of ${fmt.int(n)} ${isDetail() ? 'rows' : 'students'} (${fmt.pct(n ? v / n : null, 1)})`),
        h('div.small', i === j ? (a === 'actual' || b === 'actual' ? 'Correct predictions.' : 'The two agree.') : (a === 'actual' || b === 'actual' ? 'Wrong predictions.' : 'The two disagree.'))));
      el.xtCells.set(`${i}-${j}`, cell);
      append(grid, cell);
    });
    append(grid, h('div.bt-xt-tot', fmt.int(rowTot[i])));
  });
  append(grid, h('div.bt-xt-rh.is-tot', 'total'), colTot.map((v) => h('div.bt-xt-tot', fmt.int(v))), h('div.bt-xt-tot.is-n', fmt.int(n)));

  let plain;
  let text;
  const off = largestOffDiagonal(M);
  if (a !== 'actual' && b !== 'actual') {
    plain = `${modelName(a)} and ${modelName(b)} agree on ${fmt.int(diag)} of ${fmt.plural(n, 'student')} (${fmt.pct(n ? diag / n : null, 0)}).`;
    text = `${modelName(a)} and ${modelName(b)} agree on ${fmt.int(diag)} of ${fmt.plural(n, 'row')} (${fmt.pct(n ? diag / n : null, 1)}).`;
    if (off) text += ` The most common split: ${modelName(a)} says ${CLASSES[off[0]]} where ${modelName(b)} says ${CLASSES[off[1]]} (${fmt.plural(off[2], 'row')}).`;
  } else {
    const model = a === 'actual' ? b : a;
    plain = `${modelName(model)} is right for ${fmt.int(diag)} of ${fmt.plural(n, 'student')} (${fmt.pct(n ? diag / n : null, 0)}).`;
    text = `${modelName(model)} is right on ${fmt.int(diag)} of ${fmt.plural(n, 'labelled row')} (${fmt.pct(n ? diag / n : null, 1)}).`;
    if (off) {
      const actualClass = a === 'actual' ? CLASSES[off[0]] : CLASSES[off[1]];
      const predicted = a === 'actual' ? CLASSES[off[1]] : CLASSES[off[0]];
      text += ` Its most common error: ${actualClass} students predicted ${predicted} (${fmt.plural(off[2], 'row')}).`;
      plain += ` Most mistakes: ${actualClass} students predicted ${predicted}.`;
    }
  }
  if (R.keys.length > 2 && R.summary.agreement != null) {
    text += ` All ${R.keys.length} chosen models agree on ${fmt.int(R.summary.agreement)} of ${fmt.plural(R.summary.valid, 'row')}.`;
  }
  return { grid, text, plain };
}

function figTwoPanel(R) {
  if (!ensurePair(R)) {
    return h('section.panel.bt-fig',
      h('header.panel-head', h('div', h('h3.panel-title', 'Agreement'), h('div.panel-sub.tech', 'Cross-tabulation of two prediction sources'))),
      h('div.panel-body', emptyState('layers', 'Nothing to compare', 'Choose a second model above, or upload a file with a Target column.')));
  }
  const opts = axisOptions(R);
  const [a, b] = S.pair;
  const pick = (which) => selectCtl(opts, S.pair[which], (v) => {
    const next = [...S.pair];
    if (v === next[1 - which]) next[1 - which] = next[which];
    next[which] = v;
    S.pair = next;
    refreshFigTwo();
  }, { 'aria-label': which === 0 ? 'Rows of the cross-tabulation' : 'Columns of the cross-tabulation', class: 'bt-axis-select' });
  const { grid, text, plain } = crossFigure(R);
  const confusion = a === 'actual' || b === 'actual';
  return h('section.panel.bt-fig.bt-fig-two',
    h('header.panel-head',
      h('div', h('h3.panel-title', confusion ? 'Predicted against actual' : 'Where the models agree'),
        h('div.panel-sub', both(confusion ? 'Each cell counts students' : 'Pick any two models', 'Same encoded rows, two prediction sources')))),
    h('div.panel-body',
      h('div.bt-axes',
        h('label', h('span.field-label', 'Rows'), pick(0)),
        h('button.btn.btn-quiet.btn-sm.bt-swap', { type: 'button', title: 'Swap rows and columns', 'aria-label': 'Swap rows and columns', onclick: () => { S.pair = [S.pair[1], S.pair[0]]; refreshFigTwo(); } }, '⇄'),
        h('label', h('span.field-label', 'Columns'), pick(1))),
      grid,
      h('p.bt-take', both(plain, text)),
      figCaption(2, 'Click a cell to list those students below.', confusion
        ? 'Confusion between the Target column and one model. The outlined diagonal holds the correct predictions. Click a cell to list its rows.'
        : 'Cross-tabulation of two models on the same encoded rows. The outlined diagonal is agreement. Click a cell to list its rows.', 'POST /predict/batch · rows[*].predictions, rows[*].actual')));
}

function refreshFigTwo() {
  if (!S.result || !el.figTwo) return;
  const next = figTwoPanel(S.result);
  el.figTwo.replaceWith(next);
  el.figTwo = next;
  syncMarks();
}

// ------------------------------------------------------------------ Table 1 (Detailed): paired test
function mcnemar(rows, a, b) {
  let onlyA = 0;
  let onlyB = 0;
  for (const r of rows) {
    const ra = r.predictions[a].prediction === r.actual;
    const rb = r.predictions[b].prediction === r.actual;
    if (ra && !rb) onlyA += 1;
    else if (rb && !ra) onlyB += 1;
  }
  const m = onlyA + onlyB;
  const k = Math.min(onlyA, onlyB);
  const base = m * Math.log(0.5);
  let p = 0;
  let logC = 0;
  for (let i = 0; i <= k; i += 1) {
    if (i > 0) logC += Math.log(m - i + 1) - Math.log(i);
    p += Math.exp(logC + base);
  }
  return { onlyA, onlyB, m, p: Math.min(1, 2 * p), testable: m > 0 && 2 * 0.5 ** m < 0.05 };
}

function pairedPanel(R) {
  if (!R.labelled.length || R.keys.length < 2) return null;
  const ref = R.keys.includes('sg_fusionnet') ? 'sg_fusionnet' : R.keys[0];
  const n = R.labelled.length;
  const acc = (k) => R.summary.models[k].accuracy ?? 0;
  const lines = R.keys.filter((k) => k !== ref).map((k) => ({ k, ...mcnemar(R.labelled, k, ref), delta: acc(k) - acc(ref) }));
  const verdict = (l) => {
    if (!l.testable) return h('span.muted', 'too few disagreements to test');
    if (l.p >= 0.05) return h('span', 'within noise');
    const winner = l.onlyA > l.onlyB ? l.k : ref;
    return h('b', `${modelName(winner)} more accurate`);
  };
  const focusBtn = (key, label, count, test) => (count
    ? h('button.bt-link', { type: 'button', dataset: { fkey: key }, onclick: () => setFocus({ key, label, test }) }, fmt.int(count))
    : h('span', '0'));
  const table = h('table.table.compact.bt-paired',
    h('thead', h('tr',
      h('th', { scope: 'col' }, 'Model'),
      h('th.r', { scope: 'col' }, 'Accuracy'),
      h('th.r', { scope: 'col' }, `Δ vs ${modelName(ref)}`),
      h('th.r', { scope: 'col', title: `Rows this model gets right and ${modelName(ref)} gets wrong` }, 'Only it right'),
      h('th.r', { scope: 'col', title: `Rows ${modelName(ref)} gets right and this model gets wrong` }, `Only ${modelName(ref)} right`),
      h('th.r', { scope: 'col' }, 'p (exact)'),
      h('th', { scope: 'col' }, 'Reading'))),
    h('tbody',
      h('tr', { class: S.info[ref]?.role === 'proposed' ? 'ours' : null },
        h('td', h('span.bt-model', swatch(modelColor(ref)), modelName(ref)), h('span.muted.small', ' reference')),
        h('td.r.num', fmt.pct(acc(ref), 1)), h('td.r.muted', '—'), h('td.r.muted', '—'), h('td.r.muted', '—'), h('td.r.muted', '—'), h('td.muted', '—')),
      lines.map((l) => h('tr',
        h('td', h('span.bt-model', swatch(modelColor(l.k)), modelName(l.k))),
        h('td.r.num', fmt.pct(acc(l.k), 1)),
        h('td.r.num', fmt.signedPct(l.delta, 1)),
        h('td.r.num', focusBtn(`mc:${l.k}:a`, `${modelName(l.k)} right, ${modelName(ref)} wrong`, l.onlyA, (r) => r.valid && r.known && r.predictions[l.k].prediction === r.actual && r.predictions[ref].prediction !== r.actual)),
        h('td.r.num', focusBtn(`mc:${l.k}:b`, `${modelName(ref)} right, ${modelName(l.k)} wrong`, l.onlyB, (r) => r.valid && r.known && r.predictions[ref].prediction === r.actual && r.predictions[l.k].prediction !== r.actual)),
        h('td.r.num', l.testable ? fmtP(l.p) : '—'),
        h('td', verdict(l))))));
  const sig = lines.filter((l) => l.testable && l.p < 0.05);
  const untestable = lines.filter((l) => !l.testable).length;
  let take;
  if (!lines.some((l) => l.testable)) {
    take = `On ${fmt.plural(n, 'labelled row')} the models disagree too rarely for any test: no accuracy gap can be told apart from noise.`;
  } else if (!sig.length) {
    take = `No accuracy gap here is larger than noise (every p ≥ 0.05).${untestable ? ` ${fmt.plural(untestable, 'pair')} had too few disagreements to test.` : ''}`;
  } else {
    take = `${sig.map((l) => {
      const winner = l.onlyA > l.onlyB ? l.k : ref;
      const loser = winner === ref ? l.k : ref;
      return `${modelName(winner)} is more accurate than ${modelName(loser)} (p = ${fmtP(l.p)})`;
    }).join('; ')}.${sig.length < lines.length ? ' The other gaps are within noise.' : ''}`;
  }
  return h('section.panel.bt-paired-panel.tech',
    h('header.panel-head', h('div', h('h3.panel-title', 'Is an accuracy gap real?'), h('div.panel-sub', `Paired on the same ${fmt.plural(n, 'labelled row')}: only rows where exactly one of the two models is right can tell them apart`))),
    h('div.panel-body',
      h('div.table-wrap', table),
      h('p.bt-take', take),
      h('div.caption', h('span.fig', 'Table 1'), 'McNemar’s exact test on the rows where the two models differ in correctness; p ≥ 0.05 means the gap is within noise. Click a count to list those rows.',
        h('div.source', 'source: computed in this browser from POST /predict/batch rows[*].predictions and rows[*].actual'))));
}

// ------------------------------------------------------------------ output: rows table
function filterDefs(R) {
  const defs = [
    { id: 'all', label: 'All', test: () => true },
    { id: 'rejected', label: 'Skipped', test: (r) => !r.valid, tip: 'Rows with at least one error. They were not scored.' },
    { id: 'warnings', label: 'Warnings', test: (r) => r.valid && r.warnings.length > 0, tip: 'Scored rows with an unusual value or a note.' },
    { id: 'low', label: 'Low confidence', test: (r) => r.low, tip: `At least one model is less than ${fmt.pct(S.threshold, 0)} sure.` },
  ];
  if (R.keys.length > 1) defs.push({ id: 'disagree', label: 'Models disagree', test: (r) => r.split, tip: 'The chosen models do not all predict the same outcome.' });
  if (R.labelled.length) defs.push({ id: 'wrong', label: 'Wrong', test: (r) => r.wrong, tip: 'At least one model differs from the actual outcome.' });
  return defs;
}

function activeFilter(R) {
  if (S.focus) return S.focus;
  return filterDefs(R).find((d) => d.id === S.filter) || filterDefs(R)[0];
}

function sortValue(r, key) {
  if (key === 'row') return r.row;
  if (key === 'status') return r.valid ? (r.warnings.length ? 1 + r.warnings.length / 1000 : 0) : 2 + r.errors.length / 1000;
  if (key === 'actual') return r.known ? CLASSES.indexOf(r.actual) : null;
  if (key === 'agree') return r.valid ? (r.split ? 1 : 0) : null;
  if (key.startsWith('m:')) {
    const p = r.predictions?.[key.slice(2)];
    return p ? p.confidence : null;
  }
  return null;
}

function sortRows(list) {
  const { key, dir } = S.sort;
  const sign = dir === 'asc' ? 1 : -1;
  return [...list].sort((a, b) => {
    const va = sortValue(a, key);
    const vb = sortValue(b, key);
    if (va == null && vb == null) return a.row - b.row;
    if (va == null) return 1;
    if (vb == null) return -1;
    return (va - vb) * sign || a.row - b.row;
  });
}

function tableColumns(R) {
  return [
    { key: 'row', label: 'Row', cls: 'r', dir: 'asc' },
    { key: 'status', label: 'Status', dir: 'desc' },
    R.hasTarget && { key: 'actual', label: 'Actual', dir: 'asc' },
    ...R.keys.map((k) => ({ key: `m:${k}`, label: modelName(k), model: k, dir: 'asc', title: `Sort by ${modelName(k)}’s confidence` })),
    R.keys.length > 1 && { key: 'agree', label: 'Agree', cls: 'c', dir: 'desc' },
    { key: 'open', label: h('span.sr-only', 'Details'), sort: false, cls: 'r' },
  ].filter(Boolean);
}

function headCell(c) {
  if (c.sort === false) return h(`th${c.cls ? `.${c.cls}` : ''}`, { scope: 'col' }, c.label);
  const active = S.sort.key === c.key;
  return h(`th${c.cls ? `.${c.cls}` : ''}`, { scope: 'col', 'aria-sort': active ? (S.sort.dir === 'asc' ? 'ascending' : 'descending') : 'none', class: c.model ? 'bt-th-model' : null },
    h('button.bt-th', {
      type: 'button', title: c.title || `Sort by ${typeof c.label === 'string' ? c.label.toLowerCase() : 'this column'}`,
      onclick: () => {
        S.sort = active ? { key: c.key, dir: S.sort.dir === 'asc' ? 'desc' : 'asc' } : { key: c.key, dir: c.dir };
        S.limit = PAGE;
        renderRows();
      },
    }, c.model && swatch(modelColor(c.model)), c.label, h('span.arrow', active ? (S.sort.dir === 'asc' ? '↑' : '↓') : '')));
}

function statusTag(r) {
  if (!r.valid) return h('span.bt-st.is-bad', fmt.plural(r.errors.length, 'error'));
  if (r.warnings.length) {
    const real = r.warnings.some((w) => w.severity !== 'info');
    return h(`span.bt-st.${real ? 'is-warn' : 'is-note'}`, fmt.plural(r.warnings.length, real ? 'warning' : 'note'));
  }
  return h('span.bt-st.is-ok', 'valid');
}

function predTip(r, k) {
  const p = r.predictions[k];
  return h('div',
    h('b', `${modelName(k)} · row ${r.row}`),
    CLASSES.map((c) => h('div.mono', { style: { fontWeight: c === p.prediction ? 700 : 400 } }, `${c.padEnd(9, ' ')} ${fmt.pct(p.probabilities[c], 1)}`)),
    p.low_confidence && h('div', { style: { marginTop: '4px' } }, `Low confidence: below ${fmt.pct(S.threshold, 0)}.`),
    r.known && h('div', p.prediction === r.actual ? 'Right.' : `Wrong: actually ${r.actual}.`));
}

function predCell(r, k, compact) {
  const p = r.predictions[k];
  const wrong = r.known && p.prediction !== r.actual;
  const cell = h('td.bt-pred', { class: [wrong ? 'is-wrong' : null, p.low_confidence ? 'is-low' : null] },
    compact
      ? h(`span.bt-cls.bg-${p.prediction}.c-${p.prediction}`, { 'aria-label': `${p.prediction}${wrong ? ', wrong' : ''}` }, p.prediction[0])
      : classBadge(p.prediction),
    h('span.bt-conf', fmt.pct(p.confidence, compact ? 0 : 1)),
    p.low_confidence && (compact ? h('span.bt-lowdot', { 'aria-label': 'low confidence' }) : h('span.bt-low', 'low')),
    wrong && !compact && h('span.bt-x', { 'aria-label': `wrong, actual ${r.actual}` }, icon('x', 13)));
  bindTip(cell, () => predTip(r, k));
  return cell;
}

function toggleRow(row) {
  if (S.open.has(row)) S.open.delete(row);
  else S.open.add(row);
  renderRows();
}

// Hovering a row lights up where it sits in both figures.
function highlightRow(r, on) {
  if (!r.valid) return;
  if (S.pair && el.xtCells.size) {
    const [a, b] = S.pair;
    if (!((a === 'actual' || b === 'actual') && !r.known)) {
      el.xtCells.get(`${CLASSES.indexOf(axisValue(r, a))}-${CLASSES.indexOf(axisValue(r, b))}`)?.classList.toggle('is-hl', on);
    }
  }
  if (el.segs.size && S.result) {
    for (const k of S.result.keys) el.segs.get(`${k}|${r.predictions[k].prediction}`)?.classList.toggle('is-hl', on);
    if (r.known) el.segs.get(`actual|${r.actual}`)?.classList.toggle('is-hl', on);
  }
}

function rowEl(r, R, compact) {
  const open = S.open.has(r.row);
  const tr = h('tr.bt-r', {
    class: [!r.valid ? 'is-bad' : r.warnings.length ? (r.warnings.some((w) => w.severity !== 'info') ? 'is-warn' : 'is-note') : null, open ? 'is-open' : null],
    onclick: () => toggleRow(r.row),
    onpointerenter: () => highlightRow(r, true),
    onpointerleave: () => highlightRow(r, false),
  });
  tr.append(h('td.r.num.bt-rownum', fmt.int(r.row)), h('td', statusTag(r)));
  if (R.hasTarget) tr.append(h('td', r.known ? classBadge(r.actual) : h('span.muted', r.actual ? String(r.actual) : '—')));
  if (r.valid) {
    R.keys.forEach((k) => tr.append(predCell(r, k, compact)));
    if (R.keys.length > 1) {
      tr.append(h('td.c', r.split
        ? h('span.bt-split', { title: 'The chosen models do not all predict the same outcome' }, 'differ')
        : h('span.bt-same', { title: 'All chosen models predict the same outcome' }, '=')));
    }
  } else {
    const span = R.keys.length + (R.keys.length > 1 ? 1 : 0);
    tr.append(h('td.bt-skip', { colspan: String(span) },
      h('b', 'Not scored. '), r.errors[0]?.message || 'This row has errors.',
      r.errors.length > 1 && h('span.muted', ` (+${r.errors.length - 1} more)`)));
  }
  tr.append(h('td.r', h('button.bt-expand', { type: 'button', 'aria-expanded': String(open), 'aria-label': `${open ? 'Hide' : 'Show'} details for row ${r.row}` }, icon('chevronDown', 16))));
  return tr;
}

function issueItem(i) {
  const sev = i.severity || 'error';
  const extra = i.expected && !String(i.message).includes(String(i.expected)) ? ` Expected ${i.expected}.` : '';
  return h(`li.is-${sev}`,
    h('span.bt-sev', sev === 'info' ? 'note' : sev),
    h('span.f', i.field || i.code || 'row'),
    h('span', i.message, extra && h('span.muted', extra)));
}

function probRow(k, p) {
  return h('div.bt-prob',
    h('span.bt-prob-name', swatch(modelColor(k)), modelName(k)),
    h('span.bt-prob-bar', CLASSES.map((c) => h('i', { style: { width: `${(p.probabilities[c] * 100).toFixed(2)}%`, background: classColor(c) } }))),
    h('span.bt-prob-vals', CLASSES.map((c) => h('span', { class: c === p.prediction ? 'is-top' : null }, `${c.slice(0, 3)} ${(p.probabilities[c] * 100).toFixed(1)}`))));
}

function openInPredict(r, R) {
  store.setRecord(r.record, { id: `batch-row-${r.row}`, title: `Row ${r.row} of ${R.file.name}`, actual: r.known ? r.actual : undefined }, 'batch');
  S.ctx.navigate('predict');
}

function detailEl(r, R, colspan) {
  const issues = [...r.errors, ...r.warnings];
  const left = h('div.bt-d-col',
    h('div.micro', !r.valid ? 'Errors · row skipped' : issues.length ? 'Warnings and notes · row scored' : 'Checks'),
    issues.length
      ? h('ul.bt-issues', issues.map(issueItem))
      : h('p.small.muted', 'Every value is legal and inside the range seen in training.'));
  let right;
  if (r.valid) {
    const twins = (R.fingerprints.get(r.fingerprint) || []).filter((x) => x !== r.row);
    right = h('div.bt-d-col',
      h('div.micro', 'How sure each model is'),
      h('div.bt-probs', R.keys.map((k) => probRow(k, r.predictions[k]))),
      h('div.bt-fp.tech', 'Encoded input ', h('code', r.fingerprint), R.keys.length > 1 ? ', the same tensor for every model.' : '.',
        twins.length > 0 && h('span', ` Identical to row${twins.length > 1 ? 's' : ''} ${twins.slice(0, 6).join(', ')}${twins.length > 6 ? '…' : ''}.`)),
      h('div.row',
        h('button.btn.btn-sm.btn-primary', { type: 'button', onclick: (e) => { e.stopPropagation(); openInPredict(r, R); } }, icon('arrow', 15), 'Open in Predict'),
        h('span.small.muted', both('see why, on screen 01', `loads these ${S.nFields} values into screen 01 with SHAP`))));
  } else {
    right = h('div.bt-d-col',
      h('div.micro', 'How to fix it'),
      h('p.small', 'Correct the cells listed here and upload the file again. A bad row never blocks the rest of the file.'));
  }
  return h('tr.bt-detail', h('td', { colspan: String(colspan) }, h('div.bt-d', left, right)));
}

function classKey(compact) {
  if (!compact) return null;
  return h('span.bt-key', { 'aria-hidden': 'true' },
    CLASSES.map((c) => h('span', h(`span.bt-cls.bg-${c}.c-${c}`, c[0]), c)),
    h('span', h('span.bt-lowdot'), 'low confidence'),
    h('span', h('span.bt-cls.bt-cls-wrong', ''), 'wrong'));
}

function renderRows() {
  const R = S.result;
  if (!R || !el.tableHost) return;
  const defs = filterDefs(R);
  if (!defs.some((d) => d.id === S.filter)) S.filter = 'all';
  const active = activeFilter(R);
  const list = sortRows(R.rows.filter(active.test));
  const counts = new Map(defs.map((d) => [d.id, R.rows.filter(d.test).length]));
  const cols = tableColumns(R);
  const compact = R.keys.length >= 3;

  mount(el.filters,
    defs.map((d) => {
      const b = h('button.chip.bt-filter', {
        type: 'button', 'aria-pressed': String(!S.focus && S.filter === d.id), class: counts.get(d.id) ? null : 'is-zero',
        onclick: () => applyFilter(d.id),
      }, d.label, h('span.bt-count', fmt.int(counts.get(d.id))));
      if (d.tip) bindTip(b, () => h('div', d.tip));
      return b;
    }),
    S.focus && h('button.chip.bt-filter.bt-focus', {
      type: 'button', 'aria-pressed': 'true', title: 'Clear this selection',
      onclick: () => clearFocus(),
    }, S.focus.label, h('span.bt-count', fmt.int(list.length)), icon('x', 13)),
    classKey(compact));

  const shown = list.slice(0, S.limit);
  const tbody = h('tbody');
  for (const r of shown) {
    tbody.append(rowEl(r, R, compact));
    if (S.open.has(r.row)) tbody.append(detailEl(r, R, cols.length));
  }
  mount(el.tableHost, list.length
    ? h(`table.table.bt-table${compact ? '.is-compact' : ''}`, h('thead', h('tr', cols.map(headCell))), tbody)
    : emptyState('search', 'No rows match', S.focus ? 'Clear the selection to see every row again.' : 'Pick another filter.'));

  const sortCol = cols.find((c) => c.key === S.sort.key);
  const sortLabel = !sortCol ? 'row' : sortCol.model ? `${modelName(sortCol.model)} confidence` : String(sortCol.label).toLowerCase();
  mount(el.rowsSub, both(`${fmt.int(list.length)} of ${fmt.plural(R.rows.length, 'row')} · click a row for details`,
    `Table 2 · ${fmt.int(list.length)} of ${fmt.plural(R.rows.length, 'row')} · sorted by ${sortLabel}, ${S.sort.dir === 'asc' ? 'ascending' : 'descending'}`));
  mount(el.tableFoot,
    h('span.small.muted', `Showing ${fmt.int(Math.min(S.limit, list.length))} of ${fmt.plural(list.length, 'row')}.`),
    S.limit < list.length && h('button.btn.btn-sm', { type: 'button', onclick: () => { S.limit += PAGE; renderRows(); } }, icon('plus', 15), `Show ${fmt.int(Math.min(PAGE, list.length - S.limit))} more`),
    S.limit < list.length && list.length - S.limit > PAGE && h('button.btn.btn-quiet.btn-sm', { type: 'button', onclick: () => { S.limit = list.length; renderRows(); } }, `Show all ${fmt.int(list.length)}`));
  syncMarks();
}

// Keeps every clickable mark (chart segment, matrix cell, KPI) showing whether it is the active selection.
function syncMarks() {
  const root = el.out;
  if (!root) return;
  const fkey = S.focus?.key || null;
  root.querySelectorAll('[data-fkey]').forEach((n) => {
    const on = n.dataset.fkey === fkey;
    n.classList.toggle('is-sel', on);
    if (n.hasAttribute('aria-pressed')) n.setAttribute('aria-pressed', String(on));
  });
  root.querySelectorAll('[data-kfilter]').forEach((n) => {
    const on = !fkey && S.filter === n.dataset.kfilter;
    n.classList.toggle('is-sel', on);
    n.setAttribute('aria-pressed', String(on));
  });
  root.querySelectorAll('.bt-mix, .bt-xt').forEach((c) => c.classList.toggle('has-sel', !!c.querySelector('[data-fkey].is-sel')));
}

function scrollToRows() {
  el.rowsPanel?.scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth', block: 'start' });
}

function applyFilter(id, { scroll = false, toggle = false } = {}) {
  S.filter = toggle && !S.focus && S.filter === id ? 'all' : id;
  S.focus = null;
  S.limit = PAGE;
  renderRows();
  syncUrl();
  if (scroll && S.filter !== 'all') scrollToRows();
}

function setFocus(focus) {
  tip.hide();
  if (S.focus?.key && S.focus.key === focus.key) {
    clearFocus();
    return;
  }
  S.focus = focus;
  S.limit = PAGE;
  renderRows();
  syncUrl();
  scrollToRows();
}

function clearFocus() {
  S.focus = null;
  S.limit = PAGE;
  renderRows();
  syncUrl();
}

function rowsPanel() {
  el.filters = h('div.bt-filters', { role: 'group', 'aria-label': 'Filter rows' });
  el.tableHost = h('div.table-wrap.bt-table-wrap');
  el.tableFoot = h('div.bt-table-foot');
  el.rowsSub = h('div.panel-sub');
  el.rowsPanel = h('section.panel.bt-rows',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'Rows'), el.rowsSub),
      h('div.row', h('button.btn.btn-sm', { type: 'button', onclick: downloadResults, title: 'Row, status, actual outcome and each model’s prediction and confidence' }, icon('download', 15), 'Download results CSV'))),
    el.filters, el.tableHost, el.tableFoot);
  renderRows();
  return el.rowsPanel;
}

function downloadResults() {
  const R = S.result;
  if (!R) return;
  const keys = R.keys;
  const columns = ['row', 'status', ...(R.hasTarget ? ['actual'] : []),
    ...keys.flatMap((k) => [`${k}_prediction`, `${k}_confidence`, `${k}_low_confidence`]),
    ...(keys.length > 1 ? ['models_agree'] : []), 'problems'];
  const rows = R.rows.map((r) => {
    const out = { row: r.row, status: !r.valid ? 'rejected' : r.warnings.length ? 'valid_with_warnings' : 'valid' };
    if (R.hasTarget) out.actual = r.actual ?? '';
    for (const k of keys) {
      const p = r.predictions?.[k];
      out[`${k}_prediction`] = p ? p.prediction : '';
      out[`${k}_confidence`] = p ? p.confidence : '';
      out[`${k}_low_confidence`] = p ? (p.low_confidence ? 1 : 0) : '';
    }
    if (keys.length > 1) out.models_agree = r.valid ? (r.split ? 0 : 1) : '';
    out.problems = [...r.errors, ...r.warnings].map((i) => `${i.field ? `${i.field}: ` : ''}${i.message}`).join(' | ');
    return out;
  });
  const sep = SEPARATOR[R.file.separator] || ',';
  const base = R.file.name.replace(/\.[^.]+$/, '') || 'batch';
  download(`${base}_predictions.csv`, `${toCsv(rows, columns, sep)}\n`, 'text/csv');
  toast(`Saved ${base}_predictions.csv (${fmt.plural(rows.length, 'row')}).`, 'ok');
}

// ------------------------------------------------------------------ render
function render() {
  renderIntake();
  renderOut();
}

function renderOut() {
  if (!el.out) return;
  const out = el.out;
  const stale = S.phase === 'loading' && S.rerun && !!S.result;
  out.classList.toggle('bt-stale', stale);
  out.classList.toggle('is-fresh', S.fresh && S.phase === 'done' && !reduceMotion());
  el.figOne = null;
  el.figTwo = null;
  el.mixSvg = null;
  el.xtCells = new Map();
  el.segs = new Map();
  if (S.phase === 'done' || stale) {
    const R = S.result;
    const blocks = [filePanel(), kpiStrip(R), notesBlock(R)];
    if (R.summary.valid) {
      el.figOne = figOnePanel(R, { animate: S.fresh });
      el.figTwo = figTwoPanel(R);
      blocks.push(h('div.bt-figs', el.figOne, el.figTwo), pairedPanel(R));
    } else {
      blocks.push(h('section.panel', h('div.panel-body', emptyState('alert', 'No row could be scored', 'Every row has at least one error. Open a row below to see which cells to fix.'))));
    }
    blocks.push(rowsPanel());
    mount(out, blocks);
    fitMix({ animate: S.fresh });
    observeMix();
    runTweens(out);
    syncMarks();
    if (!stale) S.fresh = false;
    return;
  }
  if (S.phase === 'loading') {
    mount(out, filePanel(), skeleton(86), h('div.bt-figs', skeleton(250), skeleton(250)), skeleton(300));
    return;
  }
  mount(out, filePanel());
}

// The level switch only changes Fig. 1's drawing; everything else is CSS (.tech / .simple-only).
function onDetailChange() {
  tip.hide();
  if (!S.result || S.phase !== 'done') return;
  if (el.figOne) {
    const next = figOnePanel(S.result, { animate: false });
    el.figOne.replaceWith(next);
    el.figOne = next;
    fitMix();
    observeMix();
  }
  refreshFigTwo();
  renderRows();
}

// ------------------------------------------------------------------ params, events
function applyParams(params) {
  if (!params) return;
  const models = params.get('models');
  let modelsChangedNow = false;
  if (models) {
    const keys = ordered(models.split(',').map((k) => k.trim()).filter((k) => S.info[k]));
    if (keys.length && !sameKeys(keys, S.chosen)) {
      S.chosen = keys;
      modelsChangedNow = true;
      savePrefs();
      renderChips();
    }
  }
  const filter = params.get('filter');
  const row = Number.parseInt(params.get('row') || '', 10) || null;
  const file = params.get('file');
  S.pending = filter || row ? { filter, row } : null;
  if (file) {
    const same = S.file?.name === file && S.result && S.phase === 'done' && sameKeys(S.result.keys, ordered(S.chosen));
    if (same) {
      applyPending();
      renderOut();
    } else if (file === HELDOUT) {
      loadHeldout();
    } else {
      loadCase(file);
    }
    return;
  }
  if (S.result && modelsChangedNow && S.file?.blob) {
    run({ rerun: true });
    return;
  }
  if (S.result && S.pending) {
    applyPending();
    renderOut();
  }
}

function onKey(evt) {
  if (!S.ctx?.isActive()) return;
  if (evt.key === 'Escape' && el.menu && !el.menu.hidden) {
    evt.preventDefault();
    closeMenu({ focus: true });
  }
}

function onPointerDown(evt) {
  if (!el.menu || el.menu.hidden) return;
  if (!evt.target.closest?.('.bt-menu-wrap')) closeMenu();
}

function setDragging(on) {
  el.drop?.classList.toggle('over', on);
  el.veil?.classList.toggle('on', on);
}

function bindDrop() {
  let depth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', (e) => {
    if (!S.ctx?.isActive() || !hasFiles(e)) return;
    depth += 1;
    setDragging(true);
  });
  window.addEventListener('dragleave', (e) => {
    if (!S.ctx?.isActive() || !hasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) setDragging(false);
  });
  window.addEventListener('dragover', (e) => {
    if (!S.ctx?.isActive() || !hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });
  window.addEventListener('drop', (e) => {
    if (!S.ctx?.isActive() || !hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    setDragging(false);
    const files = e.dataTransfer.files;
    if (!files?.length) return;
    if (files.length > 1) toast(`Only the first of ${files.length} files is used: ${files[0].name}.`, 'warn');
    useFile(files[0], files[0].name, 'local');
  });
}

function build(root) {
  el.out = h('div.bt-out');
  // Shown over the page while a file is dragged anywhere in the window: the drop works everywhere.
  el.veil = h('div.bt-veil', { 'aria-hidden': 'true' },
    h('div.bt-veil-box', icon('upload', 30), h('b', 'Drop the file to check and score it'), h('span', `CSV or TXT, up to ${MAX_MB}`)));
  const head = pageHead({
    title: TITLE, lede: LEDE,
    actions: [
      h('span.code-ref.tech', 'POST /predict/batch'),
      h('a.btn.btn-sm', { href: '/template.csv', download: 'eduguard_template.csv' }, icon('download', 15), 'Download template'),
    ],
  });
  head.firstElementChild?.append(h('p.lede.bt-lede-more.tech', 'The server checks the whole file first, then every row on its own: bad rows are reported cell by cell and skipped, the rest are encoded once and scored by each chosen model.'));
  mount(root, head, h('div.bt-page', buildIntake(), el.out), el.veil);
  render();
}

export default {
  async mount(root, ctx) {
    S.ctx = ctx;
    el.root = root;
    mount(root, pageHead({ title: TITLE }), skeleton(230), skeleton(150));
    try {
      const [models, schema] = await Promise.all([store.need('models'), store.need('schema')]);
      S.models = models.models;
      S.info = Object.fromEntries(models.models.map((m) => [m.key, m]));
      S.threshold = models.low_confidence_threshold ?? schema.low_confidence_threshold ?? S.threshold;
      S.maxRows = schema.max_rows ?? S.maxRows;
      S.nFields = schema.raw_features?.length ?? S.nFields;
    } catch (err) {
      S.failed = true;
      mount(root,
        pageHead({ title: TITLE }),
        errorAlert(err, {
          title: 'The batch screen needs the model list',
          actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => location.reload() }, icon('refresh', 15), 'Reload page')],
        }));
      return;
    }
    try {
      const manifest = await store.need('stress');
      S.manifest = manifest;
      S.cases = new Map((manifest.cases || []).map((c) => [c.file, c]));
    } catch (err) {
      S.manifestError = asApiError(err);
    }
    loadPrefs();
    build(root);
    bindDrop();
    document.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('detailchange', onDetailChange);
    needBench().then(() => renderIntake()).catch((err) => { S.benchError = asApiError(err); renderIntake(); });
  },

  show(params) {
    if (S.failed) return;
    const sig = params ? params.toString() : '';
    if (sig === S.params) return;
    S.params = sig;
    applyParams(params);
    // Coming back through the rail (#/batch): write the loaded file back into the URL so it can be shared.
    if (!params?.get('file') && S.file && S.phase !== 'loading') syncUrl();
  },

  hide() {
    closeMenu();
    tip.hide();
    setDragging(false);
  },
};
