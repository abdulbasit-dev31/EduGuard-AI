// api.js: the only place the frontend talks to the FastAPI backend.
//
//   await api.get('/models')                       parsed JSON
//   await api.post('/predict', {model, record})    parsed JSON
//   await api.upload('/predict/batch', formData)   parsed JSON
//   await api.raw('POST', '/predict', {body: '{bad', headers: {...}})  for stress tests
//
// Every failure throws an ApiError {status, code, message, issues, hint, reference},
// built from the backend's {"error": {...}} body; a dead server becomes code 'network'.
// Results carry a non-enumerable _roundTripMs. api.log keeps the last 40 calls.

export class ApiError extends Error {
  constructor({ status = 0, code = 'http_error', message = 'Request failed.', issues = [], hint, reference, available, roundTripMs, body } = {}) {
    super(message);
    this.name = 'ApiError';
    Object.assign(this, { status, code, issues: issues || [], hint, reference, available, roundTripMs, body });
  }
}

let active = 0;
const listeners = new Set();

function progress(delta) {
  active = Math.max(0, active + delta);
  const bar = document.getElementById('progress');
  if (!bar) return;
  if (active > 0) {
    bar.classList.remove('done');
    bar.classList.add('on');
  } else {
    bar.classList.remove('on');
    bar.classList.add('done');
  }
}

function remember(entry) {
  api.log.unshift(entry);
  api.log.length = Math.min(api.log.length, 40);
  listeners.forEach((fn) => fn(entry));
}

async function request(method, path, { json, form, body, headers, timeout = 45000, quiet = false } = {}) {
  const started = performance.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  const init = { method, signal: controller.signal, headers: { ...(headers || {}) } };
  if (json !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(json);
  } else if (form !== undefined) {
    init.body = form;
  } else if (body !== undefined) {
    init.body = body;
  }
  if (!quiet) progress(1);
  let response;
  try {
    response = await fetch(path, init);
  } catch (err) {
    const aborted = err?.name === 'AbortError';
    const error = new ApiError({
      status: 0,
      code: aborted ? 'timeout' : 'network',
      message: aborted
        ? `No answer from the server after ${Math.round(timeout / 1000)} s.`
        : 'The EduGuard server is not reachable. Check that "python app/run.py" is still running, then try again.',
    });
    remember({ method, path, status: 0, ms: performance.now() - started, request: json, error: error.code, at: new Date() });
    throw error;
  } finally {
    clearTimeout(timer);
    if (!quiet) progress(-1);
  }
  const text = await response.text();
  const ms = performance.now() - started;
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  const type = response.headers.get('content-type') || '';
  if (data === null && text && !type.includes('json')) data = text;
  remember({ method, path, status: response.status, ms, request: json, response: data, at: new Date() });
  if (!response.ok) {
    const e = (data && typeof data === 'object' && data.error) || {};
    throw new ApiError({
      status: response.status,
      code: e.code || 'http_error',
      message: e.message || `The server answered HTTP ${response.status}.`,
      issues: e.issues,
      hint: e.hint,
      reference: e.reference,
      available: e.available,
      roundTripMs: ms,
      body: data,
    });
  }
  if (data && typeof data === 'object') Object.defineProperty(data, '_roundTripMs', { value: ms, enumerable: false });
  return data;
}

export const api = {
  log: [],
  get: (path, opts) => request('GET', path, opts),
  post: (path, json, opts) => request('POST', path, { ...opts, json }),
  upload: (path, form, opts) => request('POST', path, { ...opts, form }),
  raw: (method, path, opts) => request(method, path, opts),
  onCall(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
};
