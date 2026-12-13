// 07 Stress test (Defense, step 2): "Unseen stress-test: outlier row, invalid file and the
// baseline/proposed toggle". A test bench showing that every bad input comes back as a clear
// message in the page, never as a traceback (requirement F5, graceful validation).
//
//   Scoreboard  handled as expected / refused with a clear message / accepted, one tick per case
//               that fills in while Run all works through the list. Detailed adds server errors
//               (5xx, cross-checked against the /health counters), tracebacks and round trips.
//   Own file    a drop zone next to the scoreboard: the examiner's unseen file goes to
//               POST /predict/batch exactly as dropped (anywhere on the screen works too).
//   Cases       Simple: name, pass mark, outcome and the one-line message the user would see;
//               a click opens the full alert. Detailed: Table 1 with status, code, timing and the
//               raw request/response, plus Fig. 1 (every request grouped by HTTP status).
//               The files come from GET /stress (bytes from /stress/<file>) and go to
//               POST /predict/batch; nine JSON requests are built in this file.
//   Builder     one student pushed past the training range; SG-FusionNet, the Residual MLP or
//               both score it live (POST /predict or /compare, 300 ms debounce).
//   Fig. 2      top-class probability of both models while one field sweeps its legal range.
//
// Simple / Detailed: elements with class .tech only show in Detailed (app.css); the case table
// is redrawn with its other column set on 'detailchange'.
//
// URL parameters
//   run=all | run=F03,J05        run the whole bench, or some cases (those are also opened)
//   open=F07,J09                 expand cases
//   filter=all|refused|accepted|files|json|failed|pending
//   model=sg_fusionnet|resmlp|both    age= grade= units1= approved2=
//   sweep=age|grade|units1|approved2  (default approved2)
//   section=bench|own|builder|sweep   scroll there once the screen is drawn
//   Keyboard: R runs the bench (or stops it) while this screen is active.

import {
  h, s, mount, append, fmt, icon, tip, bindTip, alertBox, errorAlert, toast, segmented, pageHead,
  caption, tag, classBadge, emptyState, skeleton, jsonView, download, toCsv, typingTarget, clamp,
  isDetail, CLASSES, MODEL_SHORT, HEX, classColor, modelColor,
} from '../dom.js';
import { lineChart } from '../charts.js';
import { api, ApiError } from '../api.js';
import { store, fieldIndex, fieldLabel } from '../store.js';

const PAIR = ['sg_fusionnet', 'resmlp'];
const PAIR_FIELD = PAIR.join(',');
const PAUSE_MS = 110;                // pacing between cases in Run all, so the class can follow each mark
const PADDING_CHARS = 270 * 1024;    // J08 pads a valid record with this many characters
const HTTP_TEXT = {
  200: 'OK', 400: 'Bad Request', 404: 'Not Found', 405: 'Method Not Allowed', 413: 'Content Too Large',
  415: 'Unsupported Media Type', 422: 'Unprocessable Content', 500: 'Internal Server Error', 503: 'Service Unavailable',
};

// The four outlier-builder fields. Slider ends come from /schema: the hard domain, except that
// the admission grade starts at its training minimum (95) as the bench plan asks.
const BUILDER = [
  { key: 'age', name: 'Age at enrollment', from: 'domain', sweepStep: 5 },
  { key: 'grade', name: 'Admission grade', from: 'training', sweepStep: 5 },
  { key: 'units1', name: 'Curricular units 1st sem (enrolled)', from: 'domain', sweepStep: 3 },
  { key: 'approved2', name: 'Curricular units 2nd sem (approved)', from: 'domain', sweepStep: 3 },
];
const OUTLIER = { 'Age at enrollment': 95, 'Curricular units 1st sem (enrolled)': 45, 'Admission grade': 199 };
const DELETED = ['Admission grade', 'Tuition fees up to date', 'Curricular units 2nd sem (approved)'];

// Hand-built JSON requests. build(base) returns {json} or {raw}; base is the cleaned base record.
const JSON_CASES = [
  {
    id: 'J01', title: 'Empty record', path: '/predict', usesBase: false,
    detail: 'A request whose record object has no fields at all.',
    input: '{"record": {}}',
    expect: { status: 422, code: 'empty_input' },
    build: () => ({ json: { model: 'sg_fusionnet', record: {} } }),
  },
  {
    id: 'J02', title: 'Malformed JSON body', path: '/predict', usesBase: false,
    detail: 'The body breaks off inside a key, as if the client crashed while writing it.',
    input: '{"record": {"Age',
    expect: { status: 422, code: 'bad_request' },
    build: () => ({ raw: '{"record": {"Age' }),
  },
  {
    id: 'J03', title: 'Unknown model', path: '/predict', usesBase: true,
    detail: 'A valid record sent to a model key the server does not serve.',
    input: 'model: "gpt-5"',
    expect: { status: 404, code: 'unknown_model' },
    build: (base) => ({ json: { model: 'gpt-5', record: base } }),
  },
  {
    id: 'J04', title: 'Record sent as a file path', path: '/predict', usesBase: false,
    detail: 'Text instead of an object. The server refuses text, so a request can never make it open a file path.',
    input: 'record: "samples/unseen_student.json"',
    expect: { status: 422, code: 'bad_type' },
    build: () => ({ json: { model: 'sg_fusionnet', record: 'samples/unseen_student.json' } }),
  },
  {
    id: 'J05', title: 'Impossible values', path: '/predict', usesBase: true,
    detail: 'Age at enrollment 120 and Debtor 3. Each cell must be named with the values it allows.',
    input: 'Age at enrollment 120, Debtor 3',
    expect: { status: 422, code: 'invalid_values', fields: ['Age at enrollment', 'Debtor'] },
    build: (base) => ({ json: { model: 'sg_fusionnet', record: { ...base, 'Age at enrollment': 120, Debtor: 3 } } }),
  },
  {
    id: 'J06', title: 'Text in a numeric field', path: '/predict', usesBase: true,
    detail: 'The admission grade is the word "abc".',
    input: 'Admission grade: "abc"',
    expect: { status: 422, code: 'invalid_values', fields: ['Admission grade'] },
    build: (base) => ({ json: { model: 'sg_fusionnet', record: { ...base, 'Admission grade': 'abc' } } }),
  },
  {
    id: 'J07', title: 'Three required fields deleted', path: '/predict', usesBase: true,
    detail: `${DELETED.join(', ')} are removed. The alert must name all three.`,
    input: `record minus ${DELETED.length} fields`,
    expect: { status: 422, code: 'missing_fields', fields: DELETED },
    build: (base) => {
      const record = { ...base };
      DELETED.forEach((name) => delete record[name]);
      return { json: { model: 'sg_fusionnet', record } };
    },
  },
  {
    id: 'J08', title: 'Oversized request body', path: '/predict', usesBase: true,
    detail: 'A valid record plus a long padding string. It must be refused from its size alone.',
    input: `record + ${fmt.bytes(PADDING_CHARS)} padding`,
    expect: { status: 413, code: 'payload_too_large' },
    build: (base) => ({ json: { model: 'sg_fusionnet', record: base, padding: 'x'.repeat(PADDING_CHARS) } }),
  },
  {
    id: 'J09', title: 'Outlier student, both models', path: '/compare', usesBase: true,
    detail: 'Age 95, 45 enrolled units in semester 1, admission grade 199: legal, but outside the training data. Both models must answer, with warnings.',
    input: 'Age 95 · 45 units · grade 199',
    expect: { status: 200, code: null, models: 2, warnings: true },
    build: (base) => ({ json: { models: PAIR, record: { ...base, ...OUTLIER }, explain: false } }),
  },
];

// 'refused' / 'accepted' use the status that came back once a case has run, the expected
// status before that. simple: shown as a chip in Simple mode (the others only in Detailed,
// or while they are the active filter).
const FILTERS = [
  { id: 'all', label: 'All', simple: true, test: () => true },
  { id: 'refused', label: 'Refused', simple: true, test: (c) => outcomeOf(c) === 'refused' },
  { id: 'accepted', label: 'Accepted', simple: true, test: (c) => outcomeOf(c) === 'accepted' },
  { id: 'files', label: 'Files', test: (c) => c.kind === 'file' },
  { id: 'json', label: 'JSON', test: (c) => c.kind === 'json' },
  { id: 'failed', label: 'Not as expected', simpleIfAny: true, test: (c) => S.results.get(c.id)?.state === 'fail' },
  { id: 'pending', label: 'Not run', test: (c) => !S.results.get(c.id) },
];
const STATE_RANK = { fail: 0, running: 1, pending: 2, pass: 3 };
const tiebreak = (c) => c.order / 100000;
const COLUMNS = [
  { key: 'id', label: '#', title: 'case number', sort: (c) => c.order },
  { key: 'title', label: 'Case', title: 'case title', sort: (c) => c.title.toLowerCase() },
  { key: 'input', label: 'Input' },
  { key: 'expect', label: 'Expected', title: 'expected status', sort: (c) => c.expect.status + tiebreak(c) },
  { key: 'state', label: 'Result', title: 'result (failures first)', align: 'c', sort: (c) => STATE_RANK[S.results.get(c.id)?.state || 'pending'] + tiebreak(c) },
  { key: 'actual', label: 'Actual', title: 'actual status', sort: (c) => (S.results.get(c.id)?.status ?? 9999) + tiebreak(c) },
  { key: 'ms', label: 'Time', title: 'round trip', align: 'r', sort: (c) => S.results.get(c.id)?.ms ?? Infinity },
  { key: 'run', label: '' },
];
// Simple mode: the pass mark, the case name, refused/accepted and the message the user sees.
const COLUMNS_SIMPLE = [
  { key: 'state', label: '', sr: 'Result' },
  { key: 'title', label: 'Case' },
  { key: 'outcome', label: 'Outcome' },
  { key: 'message', label: 'What the user sees' },
  { key: 'open', label: '', sr: 'Details' },
];
const columns = () => (isDetail() ? COLUMNS : COLUMNS_SIMPLE);

// ------------------------------------------------------------------ state
const S = {
  ctx: null, ready: false, stale: false,
  schema: null, fields: null, samples: null, threshold: 0.6,
  manifest: null, manifestError: null, baseError: null,
  base: null,
  cases: [], byId: new Map(),
  results: new Map(), open: new Set(),
  filter: 'all', sort: { key: 'id', dir: 'asc' },
  running: false, stop: false, progress: 0, lastRun: null, complete: false, health: null,
  blobs: new Map(),
  own: [], ownActive: null, ownSeq: 0,
};
const B = { values: {}, model: 'both', seq: 0, out: null, error: null, busy: false };
// The sweep opens on approved units: the field where both models change class for most students.
const W = { field: 'approved2', seq: 0, data: null, key: null, error: null, busy: false, done: 0, total: 0, ms: null, visible: false, timer: null, waiting: false };
const el = { rows: new Map(), bRows: new Map(), k: {}, tiles: {}, ticks: new Map() };

// ------------------------------------------------------------------ helpers
function toNumber(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v !== 'string') return null;
  const t = v.trim().replace(',', '.');
  if (t === '') return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

function cleanRecord(record) {
  const out = {};
  for (const [key, value] of Object.entries(record || {})) {
    if (typeof value === 'string') {
      const n = toNumber(value);
      out[key] = n === null ? value.trim() : n;
    } else {
      out[key] = value;
    }
  }
  return out;
}

function median(values) {
  const a = values.filter((v) => Number.isFinite(v)).sort((p, q) => p - q);
  if (!a.length) return null;
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

function asApiError(e) {
  if (e instanceof ApiError) return e;
  return new ApiError({ status: 0, code: 'client_error', message: e?.message || String(e) });
}

// Error codes are long snake_case words; let them break after an underscore in narrow cells.
function codeText(code) {
  const parts = String(code ?? '').split('_');
  const out = [];
  parts.forEach((part, i) => {
    out.push(i < parts.length - 1 ? `${part}_` : part);
    if (i < parts.length - 1) out.push(h('wbr'));
  });
  return h('span', out);
}

// "J03, J05–J09"
function idList(ids) {
  const num = (id) => Number(id.slice(1));
  const out = [];
  let i = 0;
  while (i < ids.length) {
    let j = i;
    while (j + 1 < ids.length && ids[j + 1][0] === ids[i][0] && num(ids[j + 1]) === num(ids[j]) + 1) j += 1;
    out.push(j - i >= 2 ? `${ids[i]}–${ids[j]}` : ids.slice(i, j + 1).join(', '));
    i = j + 1;
  }
  return out.join(', ');
}

async function headHex(blob, n = 8) {
  const bytes = new Uint8Array(await blob.slice(0, n).arrayBuffer());
  return [...bytes].map((b) => b.toString(16).padStart(2, '0').toUpperCase()).join(' ');
}

function scanTraceback(body, err) {
  const text = typeof body === 'string' ? body : JSON.stringify(body ?? null);
  return /traceback/i.test(text) || /traceback/i.test(err?.message || '');
}

function statusLabel(status) {
  return status ? `HTTP ${status}` : 'no answer';
}

const isDone = (r) => !!r && (r.state === 'pass' || r.state === 'fail');

// refused (4xx with a message), accepted (200), error (5xx / no answer) or unknown.
function outcomeOfStatus(status) {
  if (status === 200) return 'accepted';
  if (status >= 400 && status < 500) return 'refused';
  return 'error';
}

function outcomeOf(c) {
  const r = S.results.get(c.id);
  if (isDone(r) && !r.harness) return outcomeOfStatus(r.status);
  return c.expect.status === 200 ? 'accepted' : 'refused';
}

// Rows carrying at least one real warning (info notes such as a rare category do not count).
function warnedRows(data) {
  return (data?.rows || []).filter((row) => (row.warnings || []).some((w) => w.severity !== 'info')).length;
}

// "1 of 3 rows scored; 2 skipped, each with the reason"
function batchLine(data) {
  const sm = data?.summary || {};
  const valid = sm.valid ?? 0;
  const invalid = sm.invalid ?? 0;
  const total = sm.rows ?? valid + invalid;
  const warned = warnedRows(data);
  const parts = [`${fmt.int(valid)} of ${fmt.plural(total, 'row')} scored`];
  if (invalid) parts.push(`${fmt.int(invalid)} skipped, each with the reason`);
  if (warned) parts.push(`${fmt.int(warned)} flagged as unusual`);
  return parts.join('; ');
}

// The one line a user would read for this response: the server's own message when the input
// is refused, a plain summary when it is accepted.
function plainMessage(r) {
  if (r.err) {
    if (!r.err.status) return r.err.message || 'No answer from the server.';
    return [r.err.message, r.err.hint].filter(Boolean).join(' ');
  }
  const d = r.data || {};
  if (d.summary) return batchLine(d);
  if (d.results) {
    const n = d.results.length;
    const warn = (d.input?.warnings || []).filter((w) => w.severity !== 'info').length;
    const who = n === 2 ? 'Both models answered' : `${fmt.plural(n, 'model')} answered`;
    return warn ? `${who}, with ${fmt.plural(warn, 'warning')}` : who;
  }
  return 'Answered.';
}

// Short facts joined by " · " that may wrap between facts, never inside one.
function facts(list) {
  const items = list.filter(Boolean);
  if (!items.length) return '—';
  return h('span', items.flatMap((text, i) => (i ? [' · ', h('span.nw', text)] : [h('span.nw', text)])));
}

// ------------------------------------------------------------------ base record
function recordProblems(record) {
  const problems = [];
  for (const name of S.schema.raw_features) {
    const field = S.fields.get(name);
    const v = toNumber(record?.[name]);
    const [lo, hi] = field?.domain || [-Infinity, Infinity];
    if (v === null || v < lo || v > hi || (field?.integer && !Number.isInteger(v))) problems.push(name);
  }
  return problems;
}

// The student shared with screen 01 when it is valid, otherwise the default unseen student.
function pickBase() {
  const fallback = { record: cleanRecord(S.samples.default), label: 'the default unseen student', origin: 'default' };
  const rec = store.record;
  if (!rec || !Object.keys(rec).length) return fallback;
  const src = store.source;
  const title = src?.title ? `${src.title}${src.edited ? ' (edited)' : ''}` : 'the record on screen 01';
  const problems = recordProblems(rec);
  if (!problems.length) return { record: cleanRecord(rec), label: title, row: src?.edited ? null : src?.row, origin: 'store' };
  return { ...fallback, note: `${title} on screen 01 has ${fmt.plural(problems.length, 'missing or invalid field')}, so the default record is used instead.` };
}

function baseLine() {
  if (!S.base) {
    const skipped = JSON_CASES.filter((j) => j.usesBase).length;
    return h('span.muted', `No base record: /schema or /samples could not be loaded, so the ${skipped} JSON cases that start from one are not listed.`);
  }
  return h('span.st-base',
    h('span.muted', 'Base record: '), h('b', S.base.label),
    S.base.row != null && h('span.mono.muted', ` · test row ${S.base.row}`),
    S.base.note && h('span.st-base-note', ` ${S.base.note}`));
}

function renderBaseLines() {
  document.querySelectorAll('[data-view="stress"] .st-base-holder').forEach((node) => mount(node, baseLine()));
}

// ------------------------------------------------------------------ cases
function buildCases() {
  const files = (S.manifest?.cases || []).map((m, i) => {
    const num = /^(\d+)[_-]/.exec(m.file)?.[1];
    return {
      id: `F${(num || String(i + 1)).padStart(2, '0')}`, kind: 'file', order: i, file: m.file, path: '/predict/batch',
      title: m.title, detail: m.detail, input: m.file,
      expect: { status: m.expect_status, code: m.expect_code || null, valid: m.expect?.valid, invalid: m.expect?.invalid, warnings: m.expect?.warnings },
    };
  });
  // Without a base record only the cases that do not start from one can be built.
  const json = JSON_CASES.map((j, i) => ({ ...j, kind: 'json', order: 1000 + i })).filter((j) => S.base || !j.usesBase);
  S.cases = [...files, ...json];
  S.byId = new Map(S.cases.map((c) => [c.id, c]));
}

async function fileBlob(name) {
  if (S.blobs.has(name)) return S.blobs.get(name);
  let res;
  try {
    res = await fetch(`/stress/${encodeURIComponent(name)}`, { cache: 'no-store' });
  } catch {
    throw new ApiError({ status: 0, code: 'network', message: `The EduGuard server is not reachable, so ${name} could not be downloaded.` });
  }
  if (!res.ok) {
    let e = {};
    try { e = (await res.json())?.error || {}; } catch { /* not JSON */ }
    throw new ApiError({ status: res.status, code: e.code || 'http_error', message: e.message || `The test file ${name} could not be downloaded (HTTP ${res.status}).` });
  }
  const blob = await res.blob();
  const entry = { blob, head: await headHex(blob) };
  S.blobs.set(name, entry);
  return entry;
}

function displayBody(json) {
  const out = { ...json };
  if (typeof out.padding === 'string') out.padding = `<${fmt.int(out.padding.length)} characters of "x", not shown>`;
  return out;
}

async function prepare(c) {
  if (c.kind === 'file') {
    const { blob, head } = await fileBlob(c.file);
    return {
      view: { method: 'POST', path: c.path, type: 'multipart/form-data', file: c.file, bytes: blob.size, head, models: PAIR_FIELD },
      send: () => {
        const form = new FormData();
        form.append('file', blob, c.file);
        form.append('models', PAIR_FIELD);
        return api.upload(c.path, form);
      },
    };
  }
  const spec = c.build(c.usesBase ? cleanRecord(S.base.record) : null);
  if (spec.raw !== undefined) {
    return {
      view: { method: 'POST', path: c.path, type: 'application/json', raw: spec.raw, bytes: new Blob([spec.raw]).size },
      send: () => api.raw('POST', c.path, { body: spec.raw, headers: { 'Content-Type': 'application/json' } }),
    };
  }
  return {
    view: { method: 'POST', path: c.path, type: 'application/json', json: displayBody(spec.json), bytes: new Blob([JSON.stringify(spec.json)]).size },
    send: () => api.post(c.path, spec.json),
  };
}

function evaluate(c, data, err) {
  const status = err ? err.status : 200;
  const code = err ? err.code : null;
  const body = err ? err.body : data;
  const traceback = scanTraceback(body, err);
  const ex = c.expect;
  const checks = [];
  const add = (label, ok, got) => checks.push({ label, ok: !!ok, got: got == null ? '' : String(got) });
  add(`HTTP ${ex.status}`, status === ex.status, statusLabel(status));
  if (ex.code) add(`code ${ex.code}`, code === ex.code, code || 'none');
  if (err && status > 0) {
    const msg = body && typeof body === 'object' ? body.error?.message : null;
    add('readable message in the body', typeof msg === 'string' && msg.trim().length > 0, msg ? `${msg.length} characters` : 'none');
  }
  if (ex.fields && err) {
    const named = new Set((err.issues || []).map((i) => i.field));
    const missing = ex.fields.filter((f) => !named.has(f));
    add(ex.fields.length === 1 ? 'names the field' : `names all ${ex.fields.length} fields`, !missing.length, missing.length ? `missing ${missing.join(', ')}` : 'all named');
  }
  if (status === 200 && data && c.kind === 'file') {
    const sm = data.summary || {};
    if (ex.valid != null) add(`${ex.valid} valid rows`, sm.valid === ex.valid, sm.valid);
    if (ex.invalid != null) add(`${ex.invalid} rejected rows`, sm.invalid === ex.invalid, sm.invalid);
    if (ex.warnings != null) add(ex.warnings ? 'rows carry warnings' : 'no warnings', ex.warnings ? sm.with_warnings > 0 : !sm.with_warnings, fmt.plural(sm.with_warnings ?? 0, 'row'));
  }
  if (status === 200 && data && ex.models) {
    const n = data.results?.length ?? 0;
    add(`${ex.models} models answered`, n === ex.models, n);
    const w = data.input?.warnings?.length ?? 0;
    if (ex.warnings) add('warnings attached', w > 0, w);
    add('identical encoded input', data.agreement?.same_input_for_all === true, data.input?.fingerprint || '');
  }
  add('no traceback in the response', !traceback, traceback ? 'found' : 'none');
  return { status, code, body, traceback, checks, pass: checks.every((x) => x.ok) };
}

async function execute(c) {
  const r = { state: 'running' };
  S.results.set(c.id, r);
  refreshCase(c);
  let request;
  try {
    request = await prepare(c);
  } catch (e) {
    const fail = asApiError(e);
    Object.assign(r, {
      state: 'fail', harness: true, status: null, code: fail.code, err: fail, body: fail.body ?? null, ms: null, request: null, traceback: false,
      checks: [{ label: 'test file downloaded from GET /stress', ok: false, got: fail.message }], at: new Date(),
    });
    refreshCase(c);
    return r;
  }
  let data = null;
  let err = null;
  const t0 = performance.now();
  try {
    data = await request.send();
  } catch (e) {
    err = asApiError(e);
  }
  const ms = data?._roundTripMs ?? err?.roundTripMs ?? performance.now() - t0;
  const verdict = evaluate(c, data, err);
  Object.assign(r, verdict, { state: verdict.pass ? 'pass' : 'fail', data, err, ms, request: request.view, at: new Date(), fresh: true });
  refreshCase(c);
  return r;
}

async function runOne(c) {
  if (S.running || S.results.get(c.id)?.state === 'running') return;
  S.open.add(c.id);
  await execute(c);
  drawBody();
}

async function healthSnapshot() {
  try {
    const hl = await api.get('/health', { quiet: true, timeout: 8000 });
    const counts = hl.requests || {};
    return { loadedAt: hl.loaded_at, x5: counts['5xx'] || 0, total: Object.values(counts).reduce((a, b) => a + b, 0) };
  } catch {
    return null;
  }
}

async function runAll() {
  if (S.running || !S.cases.length) return;
  S.running = true;
  S.stop = false;
  S.progress = 0;
  S.complete = false;
  S.health = null;
  S.results.clear();
  S.open.clear();
  if (W.busy) {
    // Pause the confidence sweep so its requests do not share the server with the bench; it
    // starts again once the run is over.
    W.seq += 1;
    W.busy = false;
    W.waiting = true;
    drawSweep();
  }
  S.cases.forEach(renderRow);
  updateRunButton();
  drawBody();
  drawStrip();
  updateSummary();
  try {
    const before = await healthSnapshot();
    for (const c of S.cases) {
      if (S.stop) break;
      await execute(c);
      S.progress += 1;
      updateRunButton();
      await sleep(PAUSE_MS);
    }
    const after = await healthSnapshot();
    S.health = { before, after };
  } catch (err) {
    toast(asApiError(err).message, 'error');
  } finally {
    S.complete = !S.stop && S.progress === S.cases.length;
    S.running = false;
    S.lastRun = new Date();
    for (const c of S.cases) if (S.results.get(c.id)?.state === 'fail') S.open.add(c.id);
    S.cases.forEach(renderRow);
    updateRunButton();
    drawBody();
    drawStrip();
    updateSummary();
    const failed = S.cases.filter((c) => S.results.get(c.id)?.state === 'fail').length;
    if (S.complete) toast(`${S.cases.length - failed} of ${S.cases.length} handled as expected.`, failed ? 'warn' : 'ok');
    if (W.waiting) sweepSoon(200);
  }
}

function stopRun() {
  S.stop = true;
}

function resetBench() {
  if (S.running) return;
  S.results.clear();
  S.open.clear();
  S.health = null;
  S.complete = false;
  S.lastRun = null;
  S.cases.forEach(renderRow);
  drawBody();
  drawStrip();
  updateSummary();
}

async function runIds(ids) {
  for (const id of ids) {
    const c = S.byId.get(id);
    if (!c || S.running) continue;
    S.open.add(id);
    await execute(c);
  }
  drawBody();
}

// ------------------------------------------------------------------ summary
function setKpi(key, value, note, state) {
  const k = el.k[key];
  if (!k) return;
  mount(k.value, value);
  mount(k.note, note);
  k.box.classList.remove('st-good', 'st-bad', 'st-idle', 'st-plain');
  k.box.classList.add(`st-${state}`);
}

function updateSummary() {
  const total = S.cases.length;
  const done = S.cases.map((c) => S.results.get(c.id)).filter(isDone);
  const failed = S.cases.filter((c) => S.results.get(c.id)?.state === 'fail');
  const passed = done.length - failed.length;
  const answered = done.filter((r) => !r.harness);
  const refused = answered.filter((r) => outcomeOfStatus(r.status) === 'refused');
  const accepted = answered.filter((r) => outcomeOfStatus(r.status) === 'accepted');
  const codes = new Set(refused.map((r) => r.code));
  const expRefused = S.cases.filter((c) => c.expect.status !== 200).length;
  const expAccepted = total - expRefused;
  drawTicks();

  // Scoreboard (both levels). Before a run the notes say what each tile should end up at.
  if (!done.length) {
    setTile('handled', '—', h('small', `/ ${total}`), S.running ? 'starting…' : 'press Run all', 'idle');
    setTile('refused', '—', null, `expected ${expRefused}`, 'idle');
    setTile('accepted', '—', null, `expected ${expAccepted}`, 'idle');
  } else {
    const allDone = done.length === total;
    let handledNote;
    if (S.running) handledNote = `${total - done.length} to go`;
    else if (failed.length) handledNote = h('span.bad', `${fmt.plural(failed.length, 'case')} not as expected`);
    else if (!allDone) handledNote = `${total - done.length} not run yet`;
    else handledNote = 'every case passed';
    setTile('handled', String(passed), h('small', `/ ${allDone ? total : done.length}`), handledNote, failed.length ? 'bad' : allDone && !S.running ? 'good' : 'idle');
    setTile('refused', String(refused.length), null,
      refused.length ? `${fmt.plural(codes.size, 'different reason')}` : `expected ${expRefused}`, 'plain');
    setTile('accepted', String(accepted.length), null, accepted.length ? 'read and scored' : `expected ${expAccepted}`, 'plain');
  }

  // Detailed: server errors, tracebacks, round trips.
  if (!done.length) {
    setKpi('x5', '—', 'counted on every response', 'idle');
    setKpi('tb', '—', 'every response body is scanned', 'idle');
    setKpi('median', '—', 'browser to server and back', 'idle');
    updateVerdict();
    return;
  }
  const x5 = done.filter((r) => r.status >= 500).length;
  let x5note = 'counted on every response';
  const hb = S.health?.before;
  const ha = S.health?.after;
  if (hb && ha) {
    x5note = hb.loadedAt !== ha.loadedAt
      ? 'the server restarted during the run'
      : `server counter: ${fmt.plural(ha.x5 - hb.x5, 'new 5xx', 'new 5xx')} (GET /health)`;
  }
  setKpi('x5', String(x5), x5note, x5 ? 'bad' : 'good');

  const tb = done.filter((r) => r.traceback).length;
  setKpi('tb', String(tb), `${fmt.plural(done.length, 'response body', 'response bodies')} scanned`, tb ? 'bad' : 'good');

  const times = done.map((r) => r.ms).filter((v) => v != null);
  const refusedMs = done.filter((r) => r.status >= 400 && r.status < 500).map((r) => r.ms);
  const acceptedMs = done.filter((r) => r.status === 200).map((r) => r.ms);
  const parts = [];
  if (refusedMs.length) parts.push(`refused ${fmt.ms(median(refusedMs))}`);
  if (acceptedMs.length) parts.push(`accepted ${fmt.ms(median(acceptedMs))}`);
  setKpi('median', fmt.ms(median(times)), parts.join(' · ') || 'browser to server and back', 'plain');
  updateVerdict();
}

function updateVerdict() {
  if (!el.verdict) return;
  const total = S.cases.length;
  const done = S.cases.filter((c) => isDone(S.results.get(c.id)));
  el.verdict.className = 'st-verdict-line';
  if (S.running) {
    const next = S.cases[Math.min(S.progress, total - 1)];
    el.verdict.classList.add('is-running');
    mount(el.verdict, h('span.st-spin'), h('span', `Checking case ${Math.min(S.progress + 1, total)} of ${total}`, next && h('span.muted', ` · ${next.title}`)));
    return;
  }
  if (!done.length) {
    mount(el.verdict, h('span.muted', 'Press ', h('b', 'Run all'), h('span.tech', ' (or ', h('kbd', 'R'), ')'), ' to send every prepared case, one by one.'));
    return;
  }
  const failed = done.filter((c) => S.results.get(c.id).state === 'fail');
  const rs = done.map((c) => S.results.get(c.id));
  const refused = rs.filter((r) => r.status >= 400 && r.status < 500);
  const accepted = rs.filter((r) => r.status === 200);
  const codes = new Set(refused.map((r) => r.code));
  const x5 = rs.filter((r) => r.status >= 500).length;
  const tb = rs.filter((r) => r.traceback).length;
  const bad = failed.length || x5 || tb;
  const lead = failed.length
    ? `${done.length - failed.length} of ${done.length} cases were handled as expected. `
    : `All ${done.length === total ? total : done.length} cases ${done.length === total ? '' : 'run so far '}were handled as expected. `;
  const plain = x5 || tb
    ? `${x5 ? fmt.plural(x5, 'server error') : ''}${x5 && tb ? ' and ' : ''}${tb ? fmt.plural(tb, 'traceback') : ''} reached the screen.`
    : 'None crashed the server or showed a traceback.';
  const body = `${fmt.plural(refused.length, 'input was', 'inputs were')} refused with ${fmt.plural(codes.size, 'distinct error code')} and a readable message; ${fmt.plural(accepted.length, 'was', 'were')} accepted with HTTP 200. `;
  const tail = `${x5 ? `${fmt.plural(x5, 'response was a', 'responses were')} server error${x5 === 1 ? '' : 's'}` : 'No response was a server error'}, and ${tb ? `${tb} contained a traceback` : 'none contained a traceback'}.`;
  const misses = failed.map((c) => {
    const r = S.results.get(c.id);
    return `${c.id} (${r.harness ? 'test file not loaded' : `${statusLabel(r.status)}${r.code ? ` ${r.code}` : ''} instead of HTTP ${c.expect.status}${c.expect.code ? ` ${c.expect.code}` : ''}`})`;
  });
  el.verdict.classList.add(bad ? 'is-bad' : 'is-ok');
  mount(el.verdict,
    h(`span.st-verdict-icon.${bad ? 'bad' : 'ok'}`, icon(bad ? 'alert' : 'ok', 18)),
    h('span',
      h('b', lead),
      h('span.simple-only', plain, failed.length ? ` Not as expected: ${failed.map((c) => c.title).join(', ')}.` : ''),
      h('span.tech', body, tail, misses.length ? ` Not as expected: ${misses.join('; ')}.` : '')));
}

// One tick per case, in run order: the progress bar of Run all.
function drawTicks() {
  if (!el.ticks.size) return;
  for (const c of S.cases) {
    const t = el.ticks.get(c.id);
    if (!t) continue;
    const state = S.results.get(c.id)?.state || 'pending';
    t.className = `st-tick ${state}`;
  }
}

function setTile(key, value, small, note, state) {
  const t = el.tiles[key];
  if (!t) return;
  mount(t.value, value, small);
  mount(t.note, note);
  t.box.classList.remove('st-good', 'st-bad', 'st-idle', 'st-plain');
  t.box.classList.add(`st-${state}`);
}

// Fig. 1: one block per case, grouped by the HTTP status that came back (expected status
// until the case has run). The 5xx slot is always drawn and has to stay empty.
function groupKey(status) {
  if (status >= 500) return '5xx';
  if (!status) return 'none';
  return String(status);
}

function groupRank(key) {
  if (key === '5xx') return 1e6;
  if (key === 'none') return 1e6 - 1;
  return Number(key);
}

function caseTip(c) {
  const r = S.results.get(c.id);
  const done = r && (r.state === 'pass' || r.state === 'fail');
  return h('div',
    h('b', `${c.id} · ${c.title}`),
    h('div.mono', `expected ${statusLabel(c.expect.status)}${c.expect.code ? ` ${c.expect.code}` : ''}`),
    done && h('div.mono', `actual   ${r.harness ? 'not sent' : statusLabel(r.status)}${r.code ? ` ${r.code}` : ''}${r.ms != null ? ` · ${fmt.ms(r.ms)}` : ''}`),
    h('div.small', !r ? 'Not run yet. Click to open the case.' : r.state === 'running' ? 'Sending…' : r.state === 'pass' ? 'Handled as expected. Click to see what the user sees.' : 'Not as expected. Click for the failed checks.'));
}

function highlight(id, on) {
  el.strip?.querySelector(`[data-id="${id}"]`)?.classList.toggle('hl', on);
  el.rows.get(id)?.tr.classList.toggle('hl', on);
}

function drawStrip() {
  if (!el.strip) return;
  if (!S.cases.length) {
    mount(el.strip);
    return;
  }
  const groups = new Map();
  for (const c of S.cases) {
    const r = S.results.get(c.id);
    const done = r && (r.state === 'pass' || r.state === 'fail') && !r.harness;
    const key = done ? groupKey(r.status) : String(c.expect.status);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(c);
  }
  if (!groups.has('5xx')) groups.set('5xx', []);
  const keys = [...groups.keys()].sort((a, b) => groupRank(a) - groupRank(b));
  const W0 = 920;
  const H0 = 74;
  const gap = 3;
  const groupGap = 18;
  const slots = keys.reduce((a, k) => a + Math.max(1, groups.get(k).length), 0);
  const bw = clamp(Math.floor((W0 - (keys.length - 1) * (groupGap - gap) - slots * gap) / slots), 18, 34);
  const svg = s('svg', { viewBox: `0 0 ${W0} ${H0}`, class: 'chart st-strip-svg', role: 'img', 'aria-label': 'Cases grouped by the HTTP status they returned' });
  let x = 1;
  for (const key of keys) {
    const items = groups.get(key);
    const x0 = x;
    const g = s('g.st-group');
    if (!items.length) {
      append(g, s('rect.st-slot', { x, y: 4, width: bw, height: 24, rx: 3 }), s('text.st-slot-text', { x: x + bw / 2, y: 16.5, 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, '0'));
      x += bw + gap;
    }
    for (const c of items) {
      const state = S.results.get(c.id)?.state || 'pending';
      const block = s('g', { class: `st-block ${state}`, 'data-id': c.id, tabindex: '-1' },
        s('rect', { x, y: 4, width: bw, height: 24, rx: 3 }),
        s('text', { x: x + bw / 2, y: 16.5, 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, c.id));
      block.addEventListener('pointerenter', (e) => { tip.show(e, caseTip(c)); highlight(c.id, true); });
      block.addEventListener('pointermove', (e) => tip.move(e));
      block.addEventListener('pointerleave', () => { tip.hide(); highlight(c.id, false); });
      block.addEventListener('click', () => { tip.hide(); openCase(c.id, { scroll: true }); });
      append(g, block);
      x += bw + gap;
    }
    const x1 = x - gap;
    const mid = (x0 + x1) / 2;
    const label = key === '5xx' ? '5xx' : key === 'none' ? 'none' : key;
    const labelText = s('text', { x: mid, y: 47, 'text-anchor': 'middle', class: key === '5xx' ? 'st-glabel st-g5' : 'st-glabel' }, label);
    append(g,
      s('line.st-bracket', { x1: x0, x2: x1, y1: 34, y2: 34 }),
      labelText,
      s('text.st-gcount', { x: mid, y: 63, 'text-anchor': 'middle' }, `×${items.length}`));
    const phrase = key === '5xx' ? 'Server error. This slot has to stay empty.' : key === 'none' ? 'No answer from the server.' : `${HTTP_TEXT[key] || 'HTTP status'}`;
    bindTip(labelText, () => h('div', h('b', key === '5xx' ? 'HTTP 5xx' : key === 'none' ? 'No HTTP status' : `HTTP ${key}`), h('div', phrase), h('div.mono', fmt.plural(items.length, 'case'))));
    append(svg, g);
    x += groupGap - gap;
  }
  mount(el.strip, svg);
}

// ------------------------------------------------------------------ bench table
function light(state, label) {
  const labels = { pending: 'Not run yet', running: 'Running', pass: 'Handled as expected', fail: 'Not as expected' };
  const text = label || labels[state];
  return h(`span.st-light.${state}`, { role: 'img', 'aria-label': text, title: text },
    state === 'pass' ? icon('check', 12) : state === 'fail' ? icon('x', 12) : null);
}

function inputCell(c) {
  if (c.kind === 'file') {
    const meta = S.blobs.get(c.file);
    return [h('div.st-file', { title: c.file }, c.file), h('div.st-sub', meta ? `${fmt.bytes(meta.blob.size)} · multipart upload` : 'multipart upload')];
  }
  return [h('div.st-file', { title: c.input }, c.input), h('div.st-sub', `POST ${c.path} · JSON`)];
}

function expectCell(c) {
  const ex = c.expect;
  let second;
  if (ex.code) second = codeText(ex.code);
  else if (c.kind === 'file') second = facts([ex.valid != null && `${ex.valid} valid`, ex.invalid != null && `${ex.invalid} rejected`, ex.warnings && 'warnings']);
  else second = facts([ex.models && `${ex.models} models`, ex.warnings && 'warnings']);
  return [h('div.st-status', `HTTP ${ex.status}`), h('div.st-code', second)];
}

function okSummary(c, r) {
  const d = r.data || {};
  if (d.summary) {
    const sm = d.summary;
    return facts([`${sm.valid} valid`, `${sm.invalid} rejected`, c.expect.warnings != null && `${sm.with_warnings} warned`]);
  }
  if (d.results) return facts([`${d.results.length} models`, fmt.plural(d.input?.warnings?.length || 0, 'warning')]);
  return 'answered';
}

function actualCell(c, r) {
  if (!r) return h('span.muted', '—');
  if (r.state === 'running') return h('span.small.muted', 'sending…');
  if (r.harness) return [h('div.st-status.miss', 'not sent'), h('div.st-code.miss', 'test file missing')];
  const statusMiss = r.status !== c.expect.status;
  const codeMiss = (!!c.expect.code && r.code !== c.expect.code) || (r.status === 200 && !r.pass);
  const second = r.status === 200 ? okSummary(c, r) : codeText(r.code);
  return [h('div.st-status', { class: statusMiss ? 'miss' : null }, statusLabel(r.status)), h('div.st-code', { class: codeMiss ? 'miss' : null }, second)];
}

function rowEntry(c) {
  let e = el.rows.get(c.id);
  if (!e) {
    e = { tr: h('tr.st-row', { 'data-id': c.id }), detail: h('tr.st-detail-row', h('td')) };
    e.tr.addEventListener('click', (evt) => {
      if (evt.target.closest('button')) return;
      toggleOpen(c.id);
    });
    e.tr.addEventListener('pointerenter', () => el.strip?.querySelector(`[data-id="${c.id}"]`)?.classList.add('hl'));
    e.tr.addEventListener('pointerleave', () => el.strip?.querySelector(`[data-id="${c.id}"]`)?.classList.remove('hl'));
    el.rows.set(c.id, e);
    renderRow(c);
  }
  return e;
}

// Refused / Accepted as a small outline tag (5xx or no answer is the only loud one).
function outcomeTag(r) {
  if (!isDone(r) || r.harness) return null;
  const kind = outcomeOfStatus(r.status);
  const text = { refused: 'Refused', accepted: 'Accepted', error: r.status ? 'Server error' : 'No answer' }[kind];
  return h(`span.st-out.${kind}`, h('i'), text);
}

function messageCell(r) {
  if (!r) return null;
  if (r.state === 'running') return h('span.st-line.muted', 'Checking…');
  if (r.harness) return h('span.st-line.bad', 'The test file could not be loaded, so nothing was sent.');
  return h('span.st-line', plainMessage(r));
}

function renderRow(c) {
  const e = el.rows.get(c.id);
  if (!e) return;
  const r = S.results.get(c.id);
  const state = r?.state || 'pending';
  const open = S.open.has(c.id);
  // fresh: the result has just come in, so its mark and message animate in once.
  const fresh = !!r?.fresh;
  if (r) r.fresh = false;
  e.tr.className = ['st-row', `is-${state}`, open ? 'open' : '', fresh ? 'fresh' : ''].filter(Boolean).join(' ');
  const expand = (cls) => h(`button.st-expand${cls}`, { type: 'button', 'aria-expanded': String(open), 'aria-label': `${open ? 'Hide' : 'Show'} details of ${c.title}`, onclick: () => toggleOpen(c.id) }, icon('chevron', 13));
  if (!isDetail()) {
    mount(e.tr,
      h('td.st-col-state.c', light(state)),
      h('td.st-col-title', h('div.st-title', c.title)),
      h('td.st-col-outcome', outcomeTag(r)),
      h('td.st-col-message', messageCell(r)),
      h('td.st-col-open.r', expand('')));
    return;
  }
  mount(e.tr,
    h('td.st-col-id', expand(''), h('span.st-id', c.id)),
    h('td.st-col-title', h('div.st-title', c.title), h('div.st-sub', { title: c.detail }, c.detail)),
    h('td.st-col-input', inputCell(c)),
    h('td.st-col-expect', expectCell(c)),
    h('td.st-col-state.c', light(state)),
    h('td.st-col-actual', actualCell(c, r)),
    h('td.st-col-ms.r', r?.ms != null ? h('span.st-ms', fmt.ms(r.ms)) : h('span.muted', '—')),
    h('td.st-col-run.r', h('button.btn.btn-sm.st-run', {
      type: 'button', disabled: S.running || state === 'running', 'aria-label': `Run case ${c.id}`, title: `Send case ${c.id} now`, onclick: () => runOne(c),
    }, icon('play', 10), 'Run')));
}

function sortedCases() {
  const col = COLUMNS.find((x) => x.key === S.sort.key && x.sort) || COLUMNS[0];
  const dir = S.sort.dir === 'desc' ? -1 : 1;
  return [...S.cases].sort((a, b) => {
    const va = col.sort(a);
    const vb = col.sort(b);
    let cmp;
    if (typeof va === 'number' && typeof vb === 'number') cmp = va === vb ? 0 : va < vb ? -1 : 1;
    else cmp = String(va).localeCompare(String(vb));
    return cmp * dir || a.order - b.order;
  });
}

function drawHead() {
  const cols = columns();
  const simple = !isDetail();
  el.table?.classList.toggle('is-simple', simple);
  mount(el.thead, h('tr', cols.map((col) => {
    const active = S.sort.key === col.key;
    const sortable = !simple && !!col.sort;
    const th = h('th', {
      scope: 'col', class: [`st-col-${col.key}`, col.align],
      'aria-sort': sortable ? (active ? (S.sort.dir === 'asc' ? 'ascending' : 'descending') : 'none') : null,
    });
    if (!sortable) {
      append(th, col.label || h('span.sr-only', col.sr || 'Run'));
      return th;
    }
    append(th, h('button.st-sort', {
      type: 'button', title: `Sort by ${col.title}`,
      onclick: () => {
        S.sort = { key: col.key, dir: active && S.sort.dir === 'asc' ? 'desc' : 'asc' };
        drawHead();
        drawBody();
      },
    }, col.label, active && h('span.arrow', S.sort.dir === 'asc' ? '↑' : '↓')));
    return th;
  })));
}

function drawBody() {
  if (!el.tbody) return;
  const span = columns().length;
  const filter = FILTERS.find((f) => f.id === S.filter) || FILTERS[0];
  const visible = sortedCases().filter(filter.test);
  const nodes = [];
  for (const c of visible) {
    const e = rowEntry(c);
    renderRow(c);
    nodes.push(e.tr);
    if (S.open.has(c.id)) {
      e.detail.firstChild.colSpan = span;
      renderDetail(c);
      nodes.push(e.detail);
    }
  }
  if (!visible.length) {
    const text = S.filter === 'failed' ? 'No case has failed so far.' : S.filter === 'pending' ? 'Every case has been run.' : 'Choose another filter.';
    nodes.push(h('tr.st-empty-row', h('td', { colspan: span }, emptyState('search', 'Nothing in this view', text))));
  }
  mount(el.tbody, nodes);
  updateChips();
}

function updateChips() {
  if (!el.chips) return;
  const detail = isDetail();
  const shown = FILTERS.filter((f) => detail || f.simple || S.filter === f.id || (f.simpleIfAny && S.cases.some(f.test)));
  mount(el.chips, shown.map((f) => {
    const n = S.cases.filter(f.test).length;
    return h('button.chip.st-chip', {
      type: 'button', 'aria-pressed': String(S.filter === f.id), 'data-filter': f.id,
      onclick: () => { S.filter = f.id; drawBody(); },
    }, f.label, h('span.st-chip-n', n));
  }));
}

function toggleOpen(id) {
  if (S.open.has(id)) S.open.delete(id);
  else S.open.add(id);
  drawBody();
}

function openCase(id, { scroll } = {}) {
  const c = S.byId.get(id);
  if (!c) return;
  const filter = FILTERS.find((f) => f.id === S.filter);
  if (filter && !filter.test(c)) S.filter = 'all';
  S.open.add(id);
  drawBody();
  if (scroll) el.rows.get(id)?.tr.scrollIntoView({ block: 'center', behavior: 'smooth' });
}

function refreshCase(c) {
  if (el.rows.has(c.id)) {
    renderRow(c);
    if (S.open.has(c.id)) renderDetail(c);
  }
  drawStrip();
  updateSummary();
  updateChips();
}

// ------------------------------------------------------------------ what the user sees
function checkList(checks) {
  return h('ul.st-checks', checks.map((x) => h(`li.${x.ok ? 'ok' : 'bad'}`,
    icon(x.ok ? 'check' : 'x', 13), h('span', x.label), h('span.mono.st-got', x.got))));
}

function requestView(view) {
  if (!view) return h('p.small.muted', 'Not sent.');
  const rows = [['Endpoint', h('span.code-ref', `${view.method} ${view.path}`)], ['Content type', h('span.mono', view.type)]];
  if (view.file) {
    rows.push(['File', h('span.mono', `${view.file} · ${fmt.bytes(view.bytes)}`)]);
    rows.push(['First bytes', h('span.mono', view.head || '(none: the file is empty)')]);
    rows.push(['models', h('span.mono', view.models)]);
  } else {
    rows.push(['Body', h('span.mono', fmt.bytes(view.bytes))]);
  }
  return h('div.st-request',
    h('dl.dl.st-dl', rows.map(([k, v]) => [h('dt', k), h('dd', v)])),
    view.raw !== undefined && h('pre.json-view.st-raw', view.raw),
    view.json && jsonView(view.json, { maxHeight: 150 }));
}

function outcomeCard(res, { compact = false } = {}) {
  const ours = res.role === 'proposed';
  const thr = res.uncertainty?.threshold ?? S.threshold;
  const low = !!res.uncertainty?.low_confidence;
  const fwd = res.latency_breakdown_ms?.model_forward;
  return h(`article.st-card${ours ? '.ours' : ''}${compact ? '.compact' : ''}`, { 'data-model': res.model },
    h('div.st-card-head',
      h('b', res.model_name || MODEL_SHORT[res.model] || res.model),
      tag(ours ? 'Proposed' : 'Baseline', 'outline'),
      h('span.spacer'),
      fwd != null && h('span.st-fwd.tech', `forward ${fmt.ms(fwd)}`)),
    h('div.st-card-verdict',
      h(`span.st-cls.c-${res.prediction}`, res.prediction),
      h('span.st-conf', fmt.pct(res.confidence, 1), h('small', 'confidence'))),
    h('div.probs', CLASSES.map((c) => {
      const p = res.probabilities?.[c] ?? 0;
      const top = c === res.prediction;
      return h(`div.prob${top ? '.top' : ''}`,
        h(`span.name.c-${c}`, c),
        h('span.bar',
          h('i', { style: { width: `${(p * 100).toFixed(1)}%`, background: classColor(c), opacity: top ? 1 : 0.5 } }),
          h('span.thr', { style: { left: `${thr * 100}%` }, title: `Low-confidence threshold ${thr.toFixed(2)}` })),
        h('span.val', fmt.pct(p, 1)));
    })),
    h(`div.st-flag.${low ? 'warn' : 'ok'}`, icon(low ? 'alert' : 'ok', 15),
      h('span', h('b', low ? 'Low-confidence flag raised' : 'Not flagged'), h('span.tech', ` · ${fmt.pct(res.confidence, 1)} ${low ? '<' : '≥'} ${thr.toFixed(2)}`))));
}

function orderPair(results) {
  return [...results].sort((a, b) => {
    const ia = PAIR.indexOf(a.model);
    const ib = PAIR.indexOf(b.model);
    return (ia < 0 ? 9 : ia) - (ib < 0 ? 9 : ib);
  });
}

function pairTakeaway(results, warnings) {
  const [a, b] = orderPair(results);
  const parts = [];
  if (a.prediction === b.prediction) parts.push(`Both models predict ${a.prediction}.`);
  else parts.push(`The models disagree: ${a.model_name} predicts ${a.prediction}, ${b.model_name} predicts ${b.prediction}.`);
  const hi = a.confidence >= b.confidence ? a : b;
  const lo = hi === a ? b : a;
  if (Math.abs(a.confidence - b.confidence) < 0.005) parts.push(`Their confidence is the same to within half a point (${fmt.pct(a.confidence, 1)}).`);
  else parts.push(`${hi.model_name} is more confident (${fmt.pct(hi.confidence, 1)} against ${fmt.pct(lo.confidence, 1)}).`);
  const flagged = [a, b].filter((r) => r.uncertainty?.low_confidence);
  if (flagged.length === 2) parts.push('Both raise the low-confidence flag.');
  else if (flagged.length === 1) parts.push(`Only ${flagged[0].model_name} raises the low-confidence flag.`);
  else if (warnings.length) parts.push(`Neither raises the low-confidence flag; only the ${fmt.plural(warnings.length, 'warning')} mark this record as unusual.`);
  else parts.push('Neither raises the low-confidence flag.');
  return parts.join(' ');
}

// inline: warnings already printed under their own field (outlier builder), summarised here.
function pairView(results, warnings, { compact = false, inline = [] } = {}) {
  const ordered = orderPair(results);
  const real = warnings.filter((w) => w.severity !== 'info');
  const infos = warnings.filter((w) => w.severity === 'info' && !inline.includes(w));
  const placed = real.filter((w) => inline.includes(w));
  const rest = real.filter((w) => !inline.includes(w));
  const title = `Predicted, with ${fmt.plural(real.length, 'warning')}`;
  let warnBlock;
  if (!real.length) warnBlock = h('div.st-note', icon('ok', 14), h('span', 'No warnings for this record.'));
  else if (!rest.length) {
    warnBlock = h('div.st-warnline', icon('alert', 15), h('span', h('b', title),
      h('span.tech', ` (${[...new Set(real.map((w) => w.code))].join(', ')})`),
      `, printed under ${real.length === 1 ? 'its field' : 'their fields'}. The record is valid but unusual for the training data: read the prediction with care.`));
  } else {
    warnBlock = alertBox({
      kind: 'warn', title,
      message: placed.length ? `${placed.length} of them appear under their fields; the others are listed here.` : 'The record is valid but unusual for the training data. Read the prediction with care.',
      issues: rest,
    });
  }
  return h('div.st-pair',
    h(`div.st-cards${ordered.length > 1 ? '.two' : ''}`, ordered.map((r) => outcomeCard(r, { compact }))),
    ordered.length > 1 && h('p.st-takeaway', pairTakeaway(ordered, real)),
    warnBlock,
    infos.length > 0 && h('div.st-note', icon('info', 14), h('span', infos.map((i) => i.message).join(' '))));
}

function modelCounts(models) {
  if (!models) return null;
  return h('div.st-mcounts.tech', Object.entries(models).map(([key, m]) => h('div',
    h('i', { style: { background: modelColor(key) } }),
    h('b', MODEL_SHORT[key] || key),
    CLASSES.map((c) => h('span', h(`span.c-${c}`, c), ` ${m.counts?.[c] ?? 0}`)),
    h('span.muted', `low confidence ${m.low_confidence ?? 0}`))));
}

function predictionTable(rows, models) {
  const keys = models?.length ? models : PAIR;
  const shown = rows.slice(0, 6);
  const hasActual = rows.some((r) => r.actual);
  return h('div.st-ptable-wrap',
    h('table.table.compact.st-ptable',
      h('thead', h('tr', h('th', 'Row'), hasActual && h('th', 'Actual'), keys.map((k) => h('th', MODEL_SHORT[k] || k)))),
      h('tbody', shown.map((r) => h('tr',
        h('td.num', r.row),
        hasActual && h('td', r.actual ? classBadge(r.actual) : h('span.muted', '—')),
        keys.map((k) => {
          const p = r.predictions?.[k];
          if (!p) return h('td', h('span.muted', r.valid ? '—' : 'rejected'));
          return h('td', h(`span.st-pcls.c-${p.prediction}`, p.prediction), ' ', h('span.mono.small', fmt.pct(p.confidence, 1)), p.low_confidence && [' ', tag('low', 'warn')]);
        }))))),
    rows.length > shown.length && h('div.small.muted', `…and ${fmt.plural(rows.length - shown.length, 'more row')}.`));
}

function batchView(data) {
  const sm = data?.summary || {};
  const rows = data?.rows || [];
  const errors = rows.filter((r) => !r.valid).flatMap((r) => (r.errors || []).map((i) => ({ ...i, row: i.row ?? r.row })));
  const warnings = rows.flatMap((r) => (r.warnings || []).filter((w) => w.severity !== 'info').map((w) => ({ ...w, row: w.row ?? r.row })));
  const infos = rows.flatMap((r) => (r.warnings || []).filter((w) => w.severity === 'info').map((w) => ({ ...w, row: w.row ?? r.row })));
  const file = data?.file;
  return h('div.st-batch',
    h('div.st-counts',
      h('div.ok', h('b', fmt.int(sm.valid ?? 0)), h('span', 'scored')),
      h(`div${sm.invalid ? '.bad' : ''}`, h('b', fmt.int(sm.invalid ?? 0)), h('span', 'skipped')),
      h(`div${sm.with_warnings ? '.warn' : ''}`, h('b', fmt.int(sm.with_warnings ?? 0)), h('span', 'with notes')),
      file && h('div.st-fileinfo.tech', h('span', `${file.separator || '?'} separated`), h('span', `${fmt.plural(file.columns ?? 0, 'column')}`), h('span', fmt.bytes(file.bytes)))),
    errors.length > 0 && alertBox({ kind: 'error', title: `${fmt.plural(sm.invalid ?? 0, 'row')} rejected, cell by cell`, message: 'These rows were skipped; the other rows were scored.', issues: errors }),
    warnings.length > 0 && alertBox({ kind: 'warn', title: `Scored, with ${fmt.plural(warnings.length, 'warning')}`, message: 'Valid but unusual for the training data.', issues: warnings }),
    infos.length > 0 && h('div.st-note.tech', icon('info', 14), h('span', infos.map((i) => `Row ${i.row}: ${i.message}`).join(' '))),
    modelCounts(sm.models),
    rows.length > 0 && predictionTable(rows, data.models));
}

function userView(c, r) {
  if (r.err) return errorAlert(r.err);
  if (r.data?.summary) return batchView(r.data);
  if (r.data?.results) return pairView(r.data.results, r.data.input?.warnings || [], { compact: true });
  return jsonView(r.data ?? null, { maxHeight: 200 });
}

function detailBody(c, r) {
  if (!r) {
    return h('div.st-detail.st-detail-pending',
      h('section.st-d-user',
        h('div.micro', 'Not run yet'),
        h('p.st-detail-text', c.detail),
        h('div.row', h('button.btn.btn-sm.btn-primary', { type: 'button', disabled: S.running, onclick: () => runOne(c) }, icon('play', 11), 'Run this case'),
          h('span.small.muted.tech', `Expected: HTTP ${c.expect.status}${c.expect.code ? ` with code ${c.expect.code}` : ''}.`))),
      h('section.st-d-request.tech', h('div.micro', 'Request'), h('p.small.muted', c.kind === 'file'
        ? `The bytes of ${c.file} are fetched from GET /stress/${c.file}, then uploaded to POST ${c.path} with models=${PAIR_FIELD}.`
        : `POST ${c.path} with ${c.input}.`)));
  }
  if (r.state === 'running') return h('div.st-detail.st-detail-pending', skeleton(110), skeleton(110));
  return detailGrid({
    user: userView(c, r),
    extra: h('button.btn.btn-sm.btn-quiet.st-again', { type: 'button', disabled: S.running, onclick: () => runOne(c) }, icon('refresh', 13), 'Run again'),
    checks: r.checks,
    request: r.request,
    responseLabel: `Response body · ${r.harness ? 'not sent' : statusLabel(r.status)}${r.ms != null ? ` · ${fmt.ms(r.ms)}` : ''}`,
    body: r.body,
    bodyHeight: 260,
  });
}

// Wide screens: two stacks (what the user sees + checks | request + response). At 1320 px and
// below the CSS lays the same four sections out as user / checks + request / response.
// Simple shows only what the user sees; the checks, request and raw response are .tech.
function detailGrid({ user, extra, checks, request, responseLabel, body, bodyHeight }) {
  return h('div.st-detail',
    h('div.st-detail-user',
      h('section.st-d-user', h('div.st-d-head', h('div.micro', 'What the user sees'), extra), user),
      h('section.st-d-checks.tech', h('div.micro', 'Checks'), checkList(checks))),
    h('div.st-detail-raw.tech',
      h('section.st-d-request', h('div.micro', 'Request'), requestView(request)),
      h('section.st-d-response', h('div.micro', responseLabel), jsonView(body ?? null, { maxHeight: bodyHeight }))));
}

function renderDetail(c) {
  const e = el.rows.get(c.id);
  if (!e) return;
  mount(e.detail.firstChild, detailBody(c, S.results.get(c.id)));
}

// ------------------------------------------------------------------ export
function exportCsv() {
  if (!S.cases.length) return;
  const rows = S.cases.map((c) => {
    const r = S.results.get(c.id);
    return {
      case: c.id, kind: c.kind, title: c.title, input: c.kind === 'file' ? c.file : `POST ${c.path} ${c.input}`,
      expected_status: c.expect.status, expected_code: c.expect.code || '',
      actual_status: r?.status ?? '', actual_code: r?.code ?? '',
      result: r?.state || 'not run', round_trip_ms: r?.ms != null ? r.ms.toFixed(2) : '',
      traceback: r ? (r.traceback ? 'yes' : 'no') : '',
      failed_checks: (r?.checks || []).filter((x) => !x.ok).map((x) => x.label).join('; '),
    };
  });
  const d = new Date();
  const two = (n) => String(n).padStart(2, '0');
  const stamp = `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}_${two(d.getHours())}${two(d.getMinutes())}`;
  download(`eduguard_stress_${stamp}.csv`, toCsv(rows, Object.keys(rows[0])), 'text/csv');
}

// ------------------------------------------------------------------ the examiner's own file
function judgeOwn(data, err) {
  const status = err ? err.status : 200;
  const body = err ? err.body : data;
  const traceback = scanTraceback(body, err);
  const msg = err && body && typeof body === 'object' ? body.error?.message : null;
  const checks = [
    { label: 'answered without a server error', ok: status > 0 && status < 500, got: statusLabel(status) },
    err
      ? { label: 'readable message in the body', ok: typeof msg === 'string' && msg.trim().length > 0, got: msg ? `${msg.length} characters` : 'none' }
      : { label: 'rows read and summarised', ok: !!data?.summary, got: data?.summary ? fmt.plural(data.summary.rows ?? 0, 'row') : 'none' },
    { label: 'no traceback in the response', ok: !traceback, got: traceback ? 'found' : 'none' },
  ];
  return { status, code: err ? err.code : null, body, traceback, checks, handled: checks.every((x) => x.ok) };
}

async function uploadOwn(file) {
  const u = { id: `U${++S.ownSeq}`, name: file.name || '(no name)', size: file.size, type: file.type, state: 'running' };
  S.own.unshift(u);
  S.ownActive = u.id;
  renderOwn();
  try {
    u.head = await headHex(file);
  } catch {
    u.state = 'unreadable';
    renderOwn();
    return;
  }
  u.view = { method: 'POST', path: '/predict/batch', type: 'multipart/form-data', file: u.name, bytes: file.size, head: u.head, models: PAIR_FIELD };
  const form = new FormData();
  form.append('file', file, file.name);
  form.append('models', PAIR_FIELD);
  let data = null;
  let err = null;
  const t0 = performance.now();
  try {
    data = await api.upload('/predict/batch', form);
  } catch (e) {
    err = asApiError(e);
  }
  u.ms = data?._roundTripMs ?? err?.roundTripMs ?? performance.now() - t0;
  Object.assign(u, judgeOwn(data, err), { data, err, state: 'done' });
  renderOwn();
}

// Several files can be dropped at once; they are sent one after the other.
async function uploadMany(files) {
  const list = [...(files || [])];
  for (const f of list) await uploadOwn(f);
}

function ownVerdict(u) {
  let plain;
  let text;
  if (u.handled && u.err) {
    plain = 'refused with a clear message, shown below.';
    text = `The server refused ${u.name} with HTTP ${u.status} (${u.code}) and a readable message. No traceback.`;
  } else if (u.handled) {
    const sm = u.data.summary;
    plain = `${batchLine(u.data)}.`;
    text = `The server read ${fmt.plural(sm.rows ?? 0, 'row')}: ${sm.valid} valid, ${sm.invalid} rejected, ${sm.with_warnings} with warnings. No traceback.`;
  } else if (!u.status) {
    plain = 'no answer from the server.';
    text = 'No answer from the server.';
  } else if (u.traceback) {
    plain = 'the answer contains a traceback.';
    text = `HTTP ${u.status}: the response contains a traceback.`;
  } else {
    plain = u.status >= 500 ? 'the server failed on this file.' : 'no readable message came back.';
    text = `HTTP ${u.status}${u.code ? ` (${u.code})` : ''}: ${u.status >= 500 ? 'a server error' : 'no readable message came back'}.`;
  }
  return h(`div.st-verdict.${u.handled ? 'ok' : 'bad'}`, icon(u.handled ? 'ok' : 'error', 18),
    h('div', h('b', u.handled ? 'Handled: ' : 'Not handled: '), h('span.simple-only', plain), h('span.tech', text)));
}

function ownDetail(u) {
  if (u.state === 'running') return h('div.stack', h('div.st-verdict', h('span.st-spin'), h('div', `Checking ${u.name}…`)), skeleton(120));
  if (u.state === 'unreadable') {
    return alertBox({ kind: 'warn', title: 'This item could not be read', message: `The browser could not read ${u.name}; folders and some shortcuts cannot be uploaded. Nothing was sent.` });
  }
  return h('div.stack.st-own-result',
    ownVerdict(u),
    detailGrid({
      user: u.err ? errorAlert(u.err) : batchView(u.data),
      checks: u.checks,
      request: u.view,
      responseLabel: `Response body · ${statusLabel(u.status)} · ${fmt.ms(u.ms)}`,
      body: u.body,
      bodyHeight: 300,
    }));
}

function ownState(u) {
  if (u.state === 'running') return 'running';
  if (u.state === 'unreadable') return 'fail';
  return u.handled ? 'pass' : 'fail';
}

function renderOwn() {
  if (!el.ownPanel) return;
  el.ownPanel.hidden = !S.own.length;
  const u = S.own.find((x) => x.id === S.ownActive);
  mount(el.ownSub, u ? [h('span.st-own-file', u.name), h('span.tech', ` · ${fmt.bytes(u.size)}`)] : null);
  mount(el.ownList, S.own.length > 1 && S.own.slice(0, 6).map((x) => {
    const state = ownState(x);
    const outcome = x.state === 'done' ? outcomeOfStatus(x.status) : null;
    return h('button.st-own-item', {
      type: 'button', 'aria-pressed': String(x.id === S.ownActive), title: x.name,
      onclick: () => { S.ownActive = x.id; renderOwn(); },
    },
    light(state, state === 'pass' ? 'Handled' : state === 'fail' ? 'Not handled' : 'Checking'),
    h('span.st-own-name', x.name),
    h('span.st-own-meta',
      h('span.simple-only', x.state === 'running' ? 'checking…' : x.state === 'unreadable' ? 'not read' : outcome === 'error' ? 'server error' : outcome),
      h('span.tech', x.state === 'running' ? 'sending…' : x.state === 'unreadable' ? 'not read' : `${statusLabel(x.status)}${x.code ? ` · ${x.code}` : ''} · ${fmt.ms(x.ms)}`)));
  }));
  mount(el.ownDetail, u ? ownDetail(u) : null);
}

function hasFiles(evt) {
  return [...(evt.dataTransfer?.types || [])].includes('Files');
}

// The drop zone sits next to the scoreboard so an unseen file can be tested at once.
function buildOwnZone() {
  const input = h('input.sr-only', { type: 'file', id: 'st-own-input', multiple: true, 'aria-label': 'Choose a file to test' });
  input.addEventListener('change', () => {
    const files = [...(input.files || [])];
    input.value = '';
    if (files.length) { uploadMany(files); showOwnSoon(); }
  });
  const zone = h('label.dropzone.st-drop', { for: 'st-own-input' },
    input,
    h('span.st-drop-icon', icon('upload', 24)),
    h('b', 'Test an unseen file'),
    h('span.st-drop-sub', 'Drop any file on this screen, or click to choose one.'),
    h('span.st-drop-tech.tech', `POST /predict/batch · models=${PAIR_FIELD} · no type filter in the browser: the server decides`));
  ['dragenter', 'dragover'].forEach((type) => zone.addEventListener(type, (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    zone.classList.add('over');
  }));
  ['dragleave', 'dragend'].forEach((type) => zone.addEventListener(type, () => zone.classList.remove('over')));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('over');
    el.ownZone?.classList.remove('dragging');
    const files = [...(e.dataTransfer?.files || [])];
    if (files.length) { uploadMany(files); showOwnSoon(); }
  });
  el.ownZone = h('section.panel.st-drop-panel', { id: 'st-own' }, zone);
  el.ownHead = el.ownZone;
  return el.ownZone;
}

// The answer panel: hidden until the first file has been dropped.
function buildOwnResult() {
  el.ownSub = h('div.panel-sub');
  el.ownList = h('div.st-own-items');
  el.ownDetail = h('div.panel-body.st-own-detail');
  el.ownPanel = h('section.panel.st-own', { hidden: true, 'aria-live': 'polite' },
    h('header.panel-head',
      h('div.st-own-title', h('h3.panel-title', 'Your file'), el.ownSub),
      el.ownList),
    el.ownDetail);
  return el.ownPanel;
}

// Bring the answer into view once the upload has started.
function showOwnSoon() {
  setTimeout(() => {
    if (!el.ownPanel || el.ownPanel.hidden) return;
    const r = el.ownPanel.getBoundingClientRect();
    if (r.top < 0 || r.top > window.innerHeight - 160) el.ownPanel.scrollIntoView({ block: 'start', behavior: 'smooth' });
  }, 60);
}

// ------------------------------------------------------------------ outlier builder
function builderRecord() {
  const record = { ...(S.base?.record || {}) };
  for (const spec of BUILDER) {
    if (spec.key in B.values) record[spec.name] = B.values[spec.key];
  }
  return record;
}

function valueState(c, v) {
  if (v === '' || v == null) return { kind: 'bad', text: 'empty' };
  const n = toNumber(v);
  if (n === null) return { kind: 'bad', text: 'not a number' };
  const [lo, hi] = c.field.domain;
  if (n < lo || n > hi) return { kind: 'bad', text: 'impossible' };
  if (c.field.integer && !Number.isInteger(n)) return { kind: 'bad', text: 'not whole' };
  const t = c.field.training;
  if (t && (n < t.min || n > t.max)) return { kind: 'warn', text: 'outside training' };
  return { kind: 'ok', text: 'inside training' };
}

function trackSvg(c, value) {
  const Wd = 300;
  const Ht = 20;
  const svg = s('svg.st-track-svg', { viewBox: `0 0 ${Wd} ${Ht}`, preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  const x = (v) => ((clamp(v, c.lo, c.hi) - c.lo) / (c.hi - c.lo || 1)) * Wd;
  const t = c.field.training;
  append(svg, s('rect', { x: 0, y: 0, width: Wd, height: Ht, class: 'out' }));
  if (t) append(svg, s('rect', { x: x(t.min), y: 0, width: Math.max(0.5, x(t.max) - x(t.min)), height: Ht, class: 'in' }));
  const hist = c.field.histogram;
  if (hist?.counts?.length) {
    const maxC = Math.max(1, ...hist.counts);
    hist.counts.forEach((count, i) => {
      if (!count) return;
      const x0 = x(hist.edges[i]);
      const x1 = x(hist.edges[i + 1]);
      if (x1 - x0 <= 0) return;
      const bh = Math.max(1.2, Math.sqrt(count / maxC) * (Ht - 3));
      append(svg, s('rect', { x: x0 + 0.3, y: Ht - bh, width: Math.max(0.6, x1 - x0 - 0.6), height: bh, class: 'bin' }));
    });
  }
  const n = toNumber(value);
  if (n !== null) {
    const st = valueState(c, value).kind;
    append(svg, s('line', { x1: x(n), x2: x(n), y1: 0, y2: Ht, class: `mark ${st}`, 'vector-effect': 'non-scaling-stroke' }));
  }
  return svg;
}

function refreshControl(key) {
  const c = el.bRows.get(key);
  if (!c) return;
  const v = B.values[key];
  const st = valueState(c, v);
  c.range.classList.toggle('warn', st.kind === 'warn');
  c.range.classList.toggle('bad', st.kind === 'bad');
  c.range.setAttribute('aria-valuetext', `${fmt.value(v)}${c.field.unit && !c.field.unit.startsWith('/') ? ` ${c.field.unit}` : ''}, ${st.text}`);
  mount(c.state, h(`span.st-state.${st.kind}`, st.text));
  mount(c.track, trackSvg(c, v));
}

function setBuilder(key, raw, from) {
  const c = el.bRows.get(key);
  if (!c) return;
  let value;
  if (typeof raw === 'number') value = raw;
  else {
    const t = String(raw).trim();
    const n = toNumber(t);
    value = t === '' ? '' : n === null ? t : n;
  }
  B.values[key] = value;
  if (from !== 'box') c.box.value = value === '' ? '' : String(value);
  const n = toNumber(value);
  if (from !== 'range' && n !== null) c.range.value = String(clamp(n, c.lo, c.hi));
  refreshControl(key);
}

function onBuilderChange(key) {
  predictSoon();
  if (key === W.field) drawSweep();
  else sweepSoon(800);
}

function builderControl(spec) {
  const field = S.fields.get(spec.name);
  const t = field.training;
  const lo = spec.from === 'training' && t ? t.min : field.domain[0];
  const hi = field.domain[1];
  const id = `st-b-${spec.key}`;
  const label = fieldLabel(S.schema, spec.name);
  const box = h('input.input.st-box', { type: 'text', id, inputmode: field.integer ? 'numeric' : 'decimal', autocomplete: 'off', spellcheck: 'false', title: `Any value can be typed here, also outside ${fmt.value(field.domain[0])}–${fmt.value(field.domain[1])}` });
  const range = h('input.st-range', { type: 'range', min: lo, max: hi, step: field.integer ? 1 : 0.1, id: `${id}-range`, 'aria-label': `${label} slider, ${fmt.value(lo)} to ${fmt.value(hi)}` });
  const c = { spec, field, lo, hi, box, range, track: h('div.st-track'), state: h('span'), msgs: h('div.st-msgs') };
  el.bRows.set(spec.key, c);
  range.addEventListener('input', () => { setBuilder(spec.key, Number(range.value), 'range'); onBuilderChange(spec.key); });
  box.addEventListener('input', () => { setBuilder(spec.key, box.value, 'box'); onBuilderChange(spec.key); });
  box.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
    e.preventDefault();
    const step = field.integer ? 1 : 0.5;
    const current = toNumber(B.values[spec.key]) ?? t?.median ?? lo;
    const next = Math.round((current + (e.key === 'ArrowUp' ? step : -step)) * 100) / 100;
    setBuilder(spec.key, next, null);
    onBuilderChange(spec.key);
  });
  const unit = field.unit ? h('span.st-unit', field.unit) : null;
  return h('div.st-ctl', { 'data-key': spec.key },
    h('div.st-ctl-head', h('label', { for: id }, label), c.state, h('span.spacer'), box, unit),
    range,
    c.track,
    h('div.st-scale',
      h('span', fmt.value(lo)),
      t && h('span.tech', `training ${fmt.value(t.min)}–${fmt.value(t.max)} · legal ${fmt.value(field.domain[0])}–${fmt.value(field.domain[1])}`),
      h('span', fmt.value(hi))),
    c.msgs);
}

function loadBuilderValues(overrides = {}) {
  for (const spec of BUILDER) {
    const v = spec.name in overrides ? overrides[spec.name] : S.base?.record?.[spec.name];
    setBuilder(spec.key, v ?? '', null);
  }
}

let predictTimer = null;
function predictSoon() {
  clearTimeout(predictTimer);
  predictTimer = setTimeout(() => predictBuilder(), 300);
}
function predictNow() {
  clearTimeout(predictTimer);
  predictBuilder();
}

function setBusy(on) {
  B.busy = on;
  el.bBusy?.classList.toggle('on', on);
}

async function predictBuilder() {
  if (!S.base || !el.bOut) return;
  const seq = ++B.seq;
  const record = builderRecord();
  const both = B.model === 'both';
  const path = both ? '/compare' : '/predict';
  const body = both ? { models: PAIR, record, explain: false } : { model: B.model, record, explain: false };
  setBusy(true);
  try {
    const resp = await api.post(path, body);
    if (seq !== B.seq) return;
    B.out = both
      ? { results: resp.results, warnings: resp.input?.warnings || [], fingerprint: resp.input?.fingerprint, server: resp.server_ms, ms: resp._roundTripMs, path }
      : { results: [resp], warnings: resp.warnings || [], fingerprint: resp.input_fingerprint, server: resp.server_ms, ms: resp._roundTripMs, path };
    B.error = null;
  } catch (err) {
    if (seq !== B.seq) return;
    B.error = asApiError(err);
  } finally {
    if (seq === B.seq) setBusy(false);
  }
  renderBuilderOut();
}

function renderBuilderOut() {
  if (!el.bOut) return;
  const issues = B.error?.issues || [];
  const warnings = B.error ? [] : B.out?.warnings || [];
  for (const c of el.bRows.values()) {
    const errs = issues.filter((i) => i.field === c.spec.name);
    const warns = warnings.filter((w) => w.field === c.spec.name);
    c.box.classList.toggle('bad', errs.length > 0);
    c.box.classList.toggle('warn', !errs.length && warns.some((w) => w.severity !== 'info'));
    mount(c.msgs,
      errs.map((i) => h('div.st-msg.bad', icon('error', 14), h('span', i.message))),
      warns.map((w) => h(`div.st-msg.${w.severity === 'info' ? 'info' : 'warn'}`, icon(w.severity === 'info' ? 'info' : 'alert', 14), h('span', w.message))));
  }
  const parts = [];
  if (B.error) {
    parts.push(errorAlert(B.error));
    if (B.out) parts.push(h('div.st-note', icon('clock', 14), h('span', 'Below: the last valid prediction. Fix the value marked in red to update it.')));
  }
  if (B.out) {
    const shown = B.error ? [] : B.out.warnings;
    const view = pairView(B.out.results, shown, { inline: shown.filter((w) => BUILDER.some((spec) => spec.name === w.field)) });
    if (B.error) view.classList.add('st-stale');
    parts.push(view);
  } else if (!B.error) {
    parts.push(skeleton(230));
  }
  mount(el.bOut, parts);
  mount(el.bMeta, B.out && !B.error ? [
    h('span.code-ref', `POST ${B.out.path}`),
    h('span', 'round trip ', h('b.mono', fmt.ms(B.out.ms))),
    B.out.server != null && h('span', 'server ', h('b.mono', fmt.ms(B.out.server))),
    B.out.fingerprint && h('span', 'input ', h('b.mono', B.out.fingerprint)),
  ] : B.error ? [h('span.code-ref', `POST ${B.model === 'both' ? '/compare' : '/predict'}`), h('span', `HTTP ${B.error.status || 'no answer'} · ${B.error.code}`)] : null);
}

function buildBuilder() {
  const controls = BUILDER.map(builderControl);
  el.bModel = segmented([
    { value: 'sg_fusionnet', label: 'Proposed', title: 'SG-FusionNet only (POST /predict)' },
    { value: 'resmlp', label: 'Residual MLP', title: 'Residual MLP only (POST /predict)' },
    { value: 'both', label: 'Both', title: 'Both models on the identical encoded input (POST /compare)' },
  ], B.model, (v) => {
    B.model = v;
    predictNow();
    drawSweep();
  }, { label: 'Model' });
  el.bBusy = h('span.st-busy', h('span.st-spin'), 'Updating');
  el.bOut = h('div.st-bout');
  el.bMeta = h('div.st-bmeta.tech');
  el.builderHead = h('h2.section', { id: 'st-builder' }, 'Outlier builder');
  const reset = h('button.btn.btn-sm.btn-quiet', { type: 'button', title: 'Put the four values back to the base record', onclick: () => { loadBuilderValues(); predictNow(); sweepSoon(300); } }, icon('refresh', 14), 'Base values');
  const outlier = h('button.btn.btn-sm', { type: 'button', title: 'Age 95, 45 enrolled units, admission grade 199 (case J09)', onclick: () => { loadBuilderValues(OUTLIER); predictNow(); sweepSoon(300); } }, icon('target', 14), 'Extreme student', h('span.tech', ' (J09)'));
  return [
    el.builderHead,
    h('p.section-lede',
      h('span.simple-only', 'Push one student past the training data. The models still answer, with a clear warning.'),
      h('span.tech', 'Start from the base student and push four fields to, or past, the edge of the training data. Every change is scored live after 300 ms. A value outside the legal range comes back as the server’s own message, under the field.')),
    h('section.panel.st-builder',
      h('header.panel-head',
        h('div', h('h3.panel-title', 'One student, four dials'), h('div.panel-sub.st-base-holder.tech', baseLine())),
        h('div.row', outlier, reset)),
      h('div.panel-body.st-builder-grid',
        h('div.st-controls', controls),
        h('div.st-bright',
          h('div.st-bbar', h('span.field-label', 'Scored by'), el.bModel, h('span.spacer'), el.bBusy),
          el.bOut,
          el.bMeta)),
      buildSweep()),
  ];
}

// ------------------------------------------------------------------ Fig. 2: sweep
function sweepPoints(c) {
  const pts = new Set();
  for (let v = c.lo; v <= c.hi + 1e-9; v += c.spec.sweepStep) pts.add(Math.round(v * 10) / 10);
  pts.add(c.hi);
  const t = c.field.training;
  if (t && t.min > c.lo && t.min < c.hi) pts.add(t.min);
  if (t && t.max > c.lo && t.max < c.hi) pts.add(t.max);
  return [...pts].sort((a, b) => a - b);
}

function sweepKey() {
  const rec = builderRecord();
  delete rec[el.bRows.get(W.field).spec.name];
  return `${W.field}|${JSON.stringify(rec)}`;
}

function sweepSoon(delay = 700) {
  clearTimeout(W.timer);
  W.timer = setTimeout(() => {
    if (!W.visible || S.running || !S.base) {
      W.waiting = true;
      return;
    }
    W.waiting = false;
    runSweep();
  }, delay);
}

async function runSweep() {
  const c = el.bRows.get(W.field);
  if (!c) return;
  const key = sweepKey();
  if (W.data && W.key === key && !W.error) {
    drawSweep();
    return;
  }
  const seq = ++W.seq;
  const xs = sweepPoints(c);
  const record = builderRecord();
  W.busy = true;
  W.done = 0;
  W.total = xs.length;
  W.error = null;
  drawSweep();
  const t0 = performance.now();
  const points = [];
  for (const x of xs) {
    let resp;
    try {
      resp = await api.post('/compare', { models: PAIR, record: { ...record, [c.spec.name]: x }, explain: false }, { quiet: true });
    } catch (err) {
      if (seq !== W.seq) return;
      W.busy = false;
      W.error = asApiError(err);
      W.data = null;
      W.key = null;
      drawSweep();
      return;
    }
    if (seq !== W.seq) return;
    points.push({ x, results: resp.results, warnings: resp.input?.warnings || [] });
    W.done = points.length;
    drawSweepStatus();
  }
  W.busy = false;
  W.ms = performance.now() - t0;
  W.data = { field: W.field, points };
  W.key = key;
  drawSweep();
}

function visibleModels() {
  return B.model === 'both' ? PAIR : [B.model];
}

function drawSweepStatus() {
  if (!el.sweepStatus) return;
  if (W.busy) mount(el.sweepStatus, h('span.st-spin'), `Scoring ${W.done} of ${W.total} values`);
  else if (W.data) mount(el.sweepStatus, h('span.tech', `${fmt.plural(W.data.points.length, 'request')} to POST /compare · ${fmt.ms(W.ms)} in total`));
  else mount(el.sweepStatus, W.waiting ? 'waits until the cases have finished' : '');
}

function sweepTakeaway(c, points) {
  const t = c.field.training;
  const lines = [];
  for (const key of visibleModels()) {
    const seq = points.map((p) => ({ x: p.x, r: p.results.find((r) => r.model === key) })).filter((q) => q.r);
    if (!seq.length) continue;
    const runs = [];
    for (const q of seq) {
      const last = runs[runs.length - 1];
      if (last && last.cls === q.r.prediction) last.to = q.x;
      else runs.push({ cls: q.r.prediction, from: q.x, to: q.x });
    }
    const inside = seq.filter((q) => t && q.x >= t.min && q.x <= t.max);
    const outside = seq.filter((q) => t && (q.x < t.min || q.x > t.max));
    const avg = (arr) => arr.reduce((a, q) => a + q.r.confidence, 0) / arr.length;
    const flagged = seq.filter((q) => q.r.uncertainty?.low_confidence).length;
    let classes;
    if (runs.length === 1) classes = `predicts ${runs[0].cls} at every sampled value`;
    else if (runs.length <= 4) classes = `predicts ${runs.map((r) => `${r.cls} ${r.from === r.to ? `at ${fmt.value(r.from)}` : `from ${fmt.value(r.from)} to ${fmt.value(r.to)}`}`).join(', then ')}`;
    else classes = `switches between ${[...new Set(runs.map((r) => r.cls))].join(' and ')} ${runs.length - 1} times`;
    const conf = inside.length && outside.length
      ? `mean top-class probability ${fmt.num(avg(inside), 2)} inside the training range, ${fmt.num(avg(outside), 2)} outside it`
      : `mean top-class probability ${fmt.num(avg(seq), 2)}`;
    lines.push({ key, text: `${MODEL_SHORT[key] || key} ${classes}; ${conf}; low-confidence flag on ${flagged} of ${seq.length} points.` });
  }
  return lines;
}

const SWEEP_W = 900;
const SWEEP_M = { top: 18, right: 22, bottom: 46, left: 58 };

function drawSweep() {
  if (!el.sweepBody) return;
  drawSweepStatus();
  const stale = W.busy && !!W.data;
  el.sweepBody.classList.toggle('st-stale', stale);
  el.sweepNotes.classList.toggle('st-stale', stale);
  const c = el.bRows.get(W.field);
  if (!c) return;
  if (W.error) {
    // A 422 on another builder field is already explained under that field: pause quietly.
    const fields = [...new Set((W.error.issues || []).map((i) => i.field).filter(Boolean))];
    if (W.error.status === 422 && fields.length) {
      mount(el.sweepBody, h('div.st-verdict', icon('info', 18), h('div',
        h('b', 'Sweep paused. '),
        `${fields.join(', ')} ${fields.length === 1 ? 'is' : 'are'} not valid (HTTP 422 ${W.error.code}; the message is under the field). Every point re-sends the builder record with only ${fieldLabel(S.schema, c.spec.name)} changed, so the other values must be valid. Fix the value marked in red and the sweep runs again.`)));
    } else {
      mount(el.sweepBody, errorAlert(W.error, { title: 'The sweep stopped' }),
        h('p.small.muted.st-gap', 'Every point re-sends the builder record with one field changed. The sweep runs again on the next change.'));
    }
    mount(el.sweepNotes);
    return;
  }
  if (!W.data || W.data.field !== W.field) {
    mount(el.sweepBody, W.busy || W.waiting || !W.visible ? skeleton(290) : emptyState('chart', 'No sweep yet', 'It runs when this figure scrolls into view.'));
    mount(el.sweepNotes);
    return;
  }
  const label = fieldLabel(S.schema, c.spec.name);
  const unit = !c.field.unit ? '' : c.field.unit.startsWith('/') ? ` (out of ${c.field.unit.slice(1)})` : ` (${c.field.unit})`;
  const t = c.field.training;
  const outside = (x) => t && (x < t.min || x > t.max);
  const series = PAIR.map((key) => ({
    key, label: MODEL_SHORT[key], color: modelColor(key), width: key === 'sg_fusionnet' ? 2.4 : 2, dash: key === 'sg_fusionnet' ? null : '6 4',
    points: W.data.points.map((p) => {
      const r = p.results.find((x) => x.model === key);
      return [p.x, r ? r.confidence : null, r?.prediction, !!r?.uncertainty?.low_confidence];
    }),
  }));
  const chart = lineChart({
    width: SWEEP_W, height: 290, margin: SWEEP_M,
    x: { domain: [c.lo, c.hi], label: `${label}${unit}`, ticks: 10, format: (v) => fmt.value(v) },
    y: { domain: [1 / 3, 1], values: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], format: (v) => v.toFixed(1), label: 'top-class probability' },
    series,
    hlines: [{ y: S.threshold, label: `low-confidence threshold ${S.threshold.toFixed(2)}`, color: HEX.warn, dash: '4 3' }],
    tipTitle: (x) => `${label} = ${fmt.value(x)}${outside(x) ? ' · outside training range' : ''}`,
    tipValue: (y, sr, pt) => `${pt[2]} ${fmt.pct(y, 1)}${pt[3] ? ' · flagged' : ''}`,
    label: `Top-class probability of both models as ${label} sweeps its range`,
  });
  const { x, y } = chart.scales;
  const shade = s('g.st-shade');
  if (t && t.min > c.lo) append(shade, s('rect', { x: x(c.lo), y: y(1), width: x(t.min) - x(c.lo), height: y(1 / 3) - y(1) }));
  if (t && t.max < c.hi) append(shade, s('rect', { x: x(t.max), y: y(1), width: x(c.hi) - x(t.max), height: y(1 / 3) - y(1) }));
  chart.insertBefore(shade, chart.firstChild);
  for (const sr of series) {
    const g = chart.querySelector(`[data-series="${sr.key}"]`);
    if (!g) continue;
    for (const p of sr.points) {
      if (p[1] == null) continue;
      append(g, s('circle', { cx: x(p[0]), cy: y(p[1]), r: 3.6, class: p[3] ? 'st-dot low' : 'st-dot', fill: p[3] ? HEX.card : classColor(p[2]), stroke: p[3] ? classColor(p[2]) : HEX.card, 'stroke-width': p[3] ? 1.8 : 1.2 }));
    }
  }
  const cur = toNumber(B.values[W.field]);
  if (cur !== null && cur >= c.lo && cur <= c.hi) {
    const layer = chart.querySelector('[data-series]')?.parentNode;
    const cx = x(cur);
    const flip = cx > SWEEP_W - SWEEP_M.right - 140;
    const mark = s('g.st-now', s('line', { x1: cx, x2: cx, y1: y(1), y2: y(1 / 3) }),
      s('text', { x: flip ? cx - 5 : cx + 5, y: y(1 / 3) - 9, 'text-anchor': flip ? 'end' : 'start' }, `this student: ${fmt.value(cur)}`));
    if (layer) chart.insertBefore(mark, layer);
  }
  const shown = visibleModels();
  for (const key of PAIR) chart.setVisible(key, shown.includes(key));
  mount(el.sweepBody, chart);
  const lines = sweepTakeaway(c, W.data.points);
  mount(el.sweepNotes,
    h('div.legend.st-sweep-legend',
      shown.map((key) => h('span', h('i.line', { style: { background: modelColor(key) } }), `${MODEL_SHORT[key]}${key === 'sg_fusionnet' ? '' : ' (dashed)'}`)),
      CLASSES.map((cls) => h('span', h('i', { style: { background: classColor(cls), borderRadius: '50%' } }), cls)),
      h('span', h('i.st-hollow'), 'flagged low confidence'),
      h('span', h('i.st-shade-key'), 'outside the training range')),
    h('div.st-sweep-lines.tech', lines.map((ln) => h('p', h('i', { style: { background: modelColor(ln.key) } }), ln.text))),
    h('div.tech', caption(2, `Top-class probability while ${label} steps through ${fmt.value(c.lo)}–${fmt.value(c.hi)} and the other 35 fields stay at the builder values. Dots are coloured by the predicted class; the y-axis starts at 1/3, the lowest possible top-class probability with three classes. One student, one field at a time: this shows how each model extrapolates, not how well it is calibrated.`,
      `POST /compare · ${fmt.plural(W.data.points.length, 'request')} · training range from GET /schema`)));
}

function buildSweep() {
  el.sweepPick = segmented(BUILDER.map((spec) => ({ value: spec.key, label: fieldLabel(S.schema, spec.name) })), W.field, (v) => {
    W.field = v;
    W.data = null;
    W.error = null;
    drawSweep();
    sweepSoon(50);
  }, { size: 'sm', label: 'Field to sweep' });
  el.sweepStatus = h('span.st-sweep-status');
  el.sweepBody = h('div.st-sweep-body');
  el.sweepNotes = h('div.st-sweep-notes');
  el.sweepPanel = h('div.st-sweep',
    h('div.st-sweep-head',
      h('div', h('h4.st-sweep-title', 'What happens past the edge'),
        h('div.small.muted.simple-only', 'How sure each model stays as one value moves across its whole range.'),
        h('div.small.muted.tech', 'Sweep one field across its range; both models score every step on the identical input.')),
      h('span.spacer'), el.sweepStatus),
    h('div.row.st-sweep-pick', h('span.small.muted', 'Sweep'), el.sweepPick),
    el.sweepBody,
    el.sweepNotes);
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      W.visible = entries.some((e) => e.isIntersecting);
      if (W.visible && (!W.data || W.waiting)) sweepSoon(60);
    }, { rootMargin: '120px' });
    io.observe(el.sweepPanel);
  } else {
    W.visible = true;
  }
  return el.sweepPanel;
}

// ------------------------------------------------------------------ page
function updateRunButton() {
  if (!el.runBtn) return;
  const n = S.cases.length;
  if (S.running) {
    el.runBtn.className = 'btn btn-ink st-runall';
    mount(el.runBtn, icon('x', 14), `Stop · ${S.progress} of ${n}`);
  } else {
    el.runBtn.className = 'btn btn-primary st-runall';
    mount(el.runBtn, icon('play', 13), `Run all ${n}`);
  }
  el.runBtn.disabled = !n;
  if (el.clearBtn) el.clearBtn.disabled = S.running;
}

function kpiCell(key, label) {
  const value = h('div.kpi-value');
  const note = h('div.kpi-note');
  const box = h('div.kpi.st-idle', h('div.kpi-label', label), value, note);
  el.k[key] = { box, value, note };
  return box;
}

function boardTile(key, label) {
  const value = h('div.st-tile-value');
  const note = h('div.st-tile-note');
  const box = h(`div.st-tile.st-tile-${key}.st-idle`, value, h('div.st-tile-label', label), note);
  el.tiles[key] = { box, value, note };
  return box;
}

// Scoreboard: three numbers, one tick per case, one sentence. Detailed adds the server-side
// evidence (5xx counter, traceback scan, round trips).
function buildBoard() {
  el.verdict = h('div.st-verdict-line', { 'aria-live': 'polite' });
  el.ticks = new Map();
  const ticks = h('div.st-ticks', { 'aria-hidden': 'true' }, S.cases.map((c) => {
    const t = h('span.st-tick.pending');
    el.ticks.set(c.id, t);
    return t;
  }));
  el.board = h('section.panel.st-board', { id: 'st-board' },
    h('div.st-board-head',
      h('h3.panel-title', 'Prepared cases'),
      h('span.st-board-sub', `${fmt.plural(S.cases.length, 'test input')}, from broken files to extreme values`)),
    h('div.st-tiles',
      boardTile('handled', 'handled as expected'),
      boardTile('refused', 'refused with a clear message'),
      boardTile('accepted', 'accepted and scored')),
    ticks,
    el.verdict,
    h('div.st-board-tech.tech',
      kpiCell('x5', 'Server errors (5xx)'),
      kpiCell('tb', 'Tracebacks shown'),
      kpiCell('median', 'Median round trip')));
  return el.board;
}

function tableCaption(n, text, source) {
  return h('div.caption', h('span.fig', `Table ${n}`), text, source && h('div.source', `source: ${source}`));
}

function buildBench() {
  el.chips = h('div.st-chips', { role: 'group', 'aria-label': 'Show cases' });
  el.thead = h('thead');
  el.tbody = h('tbody');
  el.table = h('table.table.st-bench', el.thead, el.tbody);
  el.strip = h('div.st-strip');
  const files = S.cases.filter((c) => c.kind === 'file').map((c) => c.id);
  const json = S.cases.filter((c) => c.kind === 'json').map((c) => c.id);
  const usesBase = S.cases.filter((c) => c.kind === 'json' && c.usesBase).map((c) => c.id);
  const sub = [files.length && `${fmt.plural(files.length, 'file')} from samples/stress_tests/`, json.length && `${fmt.plural(json.length, 'JSON request')}`].filter(Boolean).join(' · ');
  const legendItems = [['pass', 'handled as expected'], ['fail', 'not as expected'], ['pending', 'not run yet'], ['slot', 'server error slot: must stay empty']];
  el.benchPanel = h('section.panel.flush.st-bench-panel', { id: 'st-bench' },
    h('header.panel-head',
      h('div',
        h('h3.panel-title', 'Case by case'),
        h('div.panel-sub.simple-only', 'Click a case to see the full message.'),
        h('div.panel-sub.tech', sub || 'No cases')),
      h('div.row.st-bench-tools', el.chips,
        h('button.btn.btn-sm.btn-quiet.tech', { type: 'button', title: 'Download every case and its result as CSV', onclick: exportCsv }, icon('download', 14), 'CSV'))),
    S.manifestError && h('div.st-pad', errorAlert(S.manifestError, { title: 'The prepared files could not be listed' })),
    h('div.st-strip-wrap.tech',
      el.strip,
      h('div.legend.st-strip-legend', legendItems.map(([k, text]) => h('span', h(`i.st-key.${k}`), text))),
      caption(1, 'Where each request landed. One block per case, placed under the HTTP status the server returned (under the expected status until it has run). Hover a block for its numbers; click it to open the case.', 'POST /predict/batch · /predict · /compare, live')),
    h('div.table-wrap', el.table),
    h('div.st-pad.st-table-cap.tech',
      tableCaption(1, [
        files.length ? `${idList(files)} upload the files listed by GET /stress to POST /predict/batch with models ${PAIR_FIELD}. ` : '',
        json.length ? `${idList(json)} are JSON requests built on this page${usesBase.length ? `; ${idList(usesBase)} start from the base record` : ''}. ` : '',
        'A case passes only when the HTTP status, the error code and every check in its row match. Click a row to see what the user sees and the raw response.',
      ].join(''), 'samples/stress_tests/manifest.json via GET /stress · live responses'),
      h('div.small.st-base-holder', baseLine())));
  drawHead();
  drawBody();
  drawStrip();
  return el.benchPanel;
}

function scrollToSection(name) {
  const target = { bench: el.benchPanel, own: el.ownHead, builder: el.builderHead, sweep: el.sweepPanel }[name];
  if (target) setTimeout(() => target.scrollIntoView({ block: 'start' }), 120);
}

function applyParams(params) {
  if (!params || !S.ready) return;
  const filter = params.get('filter');
  if (filter && FILTERS.some((f) => f.id === filter)) {
    S.filter = filter;
    drawBody();
  }
  if (el.bRows.size) {
    let builderChanged = false;
    const model = params.get('model');
    if (model && ['sg_fusionnet', 'resmlp', 'both'].includes(model) && model !== B.model) {
      B.model = model;
      el.bModel.set(model);
      builderChanged = true;
    }
    for (const spec of BUILDER) {
      const v = params.get(spec.key);
      if (v != null && v !== '') {
        setBuilder(spec.key, v, null);
        builderChanged = true;
      }
    }
    const sweep = params.get('sweep');
    if (sweep && el.bRows.has(sweep) && sweep !== W.field) {
      W.field = sweep;
      W.data = null;
      el.sweepPick.set(sweep);
      builderChanged = true;
    }
    if (builderChanged) {
      predictNow();
      drawSweep();
      sweepSoon(200);
    }
  }
  const run = params.get('run');
  if (run === 'all') runAll();
  else if (run) runIds(run.split(',').map((x) => x.trim().toUpperCase()).filter((id) => S.byId.has(id)));
  const open = params.get('open');
  if (open) {
    open.split(',').map((x) => x.trim().toUpperCase()).forEach((id) => { if (S.byId.has(id)) S.open.add(id); });
    drawBody();
  }
  const section = params.get('section');
  if (section) scrollToSection(section);
}

function onKey(evt) {
  if (!S.ctx?.isActive() || typingTarget(evt) || evt.ctrlKey || evt.metaKey || evt.altKey) return;
  if (evt.key === 'r' || evt.key === 'R') {
    evt.preventDefault();
    if (S.running) stopRun();
    else runAll();
  }
}

// While a file is dragged over this screen the drop zone lights up, wherever the pointer is.
let dragTimer = null;
function onWindowDragOver(evt) {
  if (!S.ctx?.isActive() || !hasFiles(evt)) return;
  evt.preventDefault();
  el.ownZone?.classList.add('dragging');
  clearTimeout(dragTimer);
  dragTimer = setTimeout(() => el.ownZone?.classList.remove('dragging'), 220);
}

function onWindowDrop(evt) {
  el.ownZone?.classList.remove('dragging');
  if (!S.ctx?.isActive() || !hasFiles(evt) || evt.defaultPrevented) return;
  evt.preventDefault();
  const files = [...(evt.dataTransfer?.files || [])];
  if (files.length) { uploadMany(files); showOwnSoon(); }
}

async function load() {
  const [stress, schema, samples, models] = await Promise.allSettled([
    store.need('stress'), store.need('schema'), store.need('samples'), store.need('models'),
  ]);
  S.manifest = stress.status === 'fulfilled' ? stress.value : null;
  S.manifestError = stress.status === 'rejected' ? asApiError(stress.reason) : null;
  S.baseError = schema.status === 'rejected' ? asApiError(schema.reason) : samples.status === 'rejected' ? asApiError(samples.reason) : null;
  if (!S.baseError) {
    S.schema = schema.value;
    S.fields = fieldIndex(S.schema);
    S.samples = samples.value;
    S.threshold = S.schema.low_confidence_threshold ?? S.threshold;
    S.base = pickBase();
  }
  if (models.status === 'fulfilled') S.threshold = models.value.low_confidence_threshold ?? S.threshold;
  buildCases();
}

function render(root) {
  el.runBtn = h('button.btn.btn-primary.st-runall', { type: 'button', onclick: () => (S.running ? stopRun() : runAll()) });
  el.clearBtn = h('button.btn.btn-quiet', { type: 'button', title: 'Forget every result on this screen', onclick: resetBench }, icon('refresh', 15), 'Clear');
  const jump = (name, label) => h('button.btn.btn-sm.btn-quiet.st-jump', { type: 'button', onclick: () => scrollToSection(name) }, icon('arrow', 13), label);
  const n = S.cases.length;
  const head = pageHead({
    num: '07', section: 'Defense', title: 'Stress test',
    lede: [
      h('span.simple-only', 'Every bad input gets a clear message: what is wrong and how to fix it. Never a crash.'),
      h('span.tech', `Every bad input has to come back as a clear message, never a traceback. Run the ${fmt.plural(n, 'prepared case')}, drop in a file nobody has seen, or push one student outside the training range and compare both models live.`),
    ],
    actions: [
      h('div.st-head-actions',
        h('div.row.st-head-main', h('span.small.muted.tech', h('kbd', 'R'), ' runs all'), el.clearBtn, el.runBtn),
        S.base && h('div.row.st-head-jumps', jump('builder', 'Outlier builder'))),
    ],
  });
  const left = n ? buildBoard() : S.manifestError ? errorAlert(S.manifestError, { title: 'The prepared files could not be listed' }) : h('div');
  const sections = [head, h('div.st-top', left, buildOwnZone()), buildOwnResult()];
  if (n) sections.push(buildBench());
  if (S.base) sections.push(...buildBuilder());
  else if (S.baseError) {
    sections.push(h('h2.section', 'Outlier builder'),
      errorAlert(S.baseError, { title: 'The builder needs /schema and /samples', actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => location.reload() }, icon('refresh', 14), 'Reload page')] }));
  }
  mount(root, sections);
  updateRunButton();
  updateSummary();
  renderOwn();
  if (S.base) {
    loadBuilderValues();
    renderBuilderOut();
    drawSweep();
  }
}

// The case table has a different column set per level, so it is redrawn on the switch;
// everything else follows the .tech / .simple-only classes.
function onDetailChange() {
  if (!S.ready || !el.thead) return;
  tip.hide();
  drawHead();
  drawBody();
}

export default {
  async mount(root, ctx) {
    S.ctx = ctx;
    mount(root, pageHead({ num: '07', section: 'Defense', title: 'Stress test' }), skeleton(96), h('div', { style: { height: '16px' } }), skeleton(420));
    await load();
    render(root);
    S.ready = true;
    if (S.base) predictNow();
    store.on('record', () => {
      if (!S.schema || !S.samples) return;
      S.stale = true;
      if (ctx.isActive()) this.refreshBase();
    });
    document.addEventListener('keydown', onKey);
    window.addEventListener('dragover', onWindowDragOver);
    window.addEventListener('drop', onWindowDrop);
    window.addEventListener('detailchange', onDetailChange);
  },

  refreshBase() {
    if (!S.stale || !S.schema || !S.samples) return;
    S.stale = false;
    const before = JSON.stringify(S.base?.record);
    S.base = pickBase();
    renderBaseLines();
    if (before !== JSON.stringify(S.base.record) && el.bRows.size) {
      loadBuilderValues();
      predictNow();
      W.data = null;
      drawSweep();
      sweepSoon(300);
    }
  },

  show(params) {
    if (!S.ready) return;
    this.refreshBase();
    applyParams(params);
  },

  hide() {
    tip.hide();
  },
};
