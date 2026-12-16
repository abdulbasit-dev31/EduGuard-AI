// bench.js: the 24 stress tests and the rules that decide whether each one was handled well.
// Both versions of the stress screen run these: 15 files listed by GET /stress, uploaded to
// POST /predict/batch, and nine JSON requests built here.
//
//   buildCases(manifest, hasBase)      the list of cases
//   prepare(c, baseRecord)             {view, send()} for one case
//   evaluate(c, data, err)             {pass, checks, status, code, ...} against c.expect

import { fmt } from './dom.js';
import { api, ApiError } from './api.js';
import { toNumber } from './whatif.js';

export const PAIR = ['sg_fusionnet', 'resmlp'];
export const PAIR_FIELD = PAIR.join(',');
const PADDING_CHARS = 270 * 1024;    // J08 pads a valid record with this many characters

export const blobs = new Map(); // test files already downloaded: name -> {blob, head}

export const OUTLIER = { 'Age at enrollment': 95, 'Curricular units 1st sem (enrolled)': 45, 'Admission grade': 199 };
const DELETED = ['Admission grade', 'Tuition fees up to date', 'Curricular units 2nd sem (approved)'];

// Hand-built JSON requests. build(base) returns {json} or {raw}; base is the cleaned base record.
export const JSON_CASES = [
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

export function cleanRecord(record) {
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

export function asApiError(e) {
  if (e instanceof ApiError) return e;
  return new ApiError({ status: 0, code: 'client_error', message: e?.message || String(e) });
}

export async function headHex(blob, n = 8) {
  const bytes = new Uint8Array(await blob.slice(0, n).arrayBuffer());
  return [...bytes].map((b) => b.toString(16).padStart(2, '0').toUpperCase()).join(' ');
}

export function scanTraceback(body, err) {
  const text = typeof body === 'string' ? body : JSON.stringify(body ?? null);
  return /traceback/i.test(text) || /traceback/i.test(err?.message || '');
}

export function statusLabel(status) {
  return status ? `HTTP ${status}` : 'no answer';
}

// Without a base record only the cases that do not start from one can be built.
export function buildCases(manifest, hasBase) {
  const files = (manifest?.cases || []).map((m, i) => {
    const num = /^(\d+)[_-]/.exec(m.file)?.[1];
    return {
      id: `F${(num || String(i + 1)).padStart(2, '0')}`, kind: 'file', order: i, file: m.file, path: '/predict/batch',
      title: m.title, detail: m.detail, input: m.file,
      expect: { status: m.expect_status, code: m.expect_code || null, valid: m.expect?.valid, invalid: m.expect?.invalid, warnings: m.expect?.warnings },
    };
  });
  const json = JSON_CASES.map((j, i) => ({ ...j, kind: 'json', order: 1000 + i })).filter((j) => hasBase || !j.usesBase);
  return [...files, ...json];
}

async function fileBlob(name) {
  if (blobs.has(name)) return blobs.get(name);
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
  blobs.set(name, entry);
  return entry;
}

function displayBody(json) {
  const out = { ...json };
  if (typeof out.padding === 'string') out.padding = `<${fmt.int(out.padding.length)} characters of "x", not shown>`;
  return out;
}

export async function prepare(c, base) {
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
  const spec = c.build(c.usesBase ? cleanRecord(base) : null);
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

export function evaluate(c, data, err) {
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
