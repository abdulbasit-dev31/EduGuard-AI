// store.js: shared state between views, plus cached GET resources.
//
//   await store.need('schema')      GET /schema once, then cached (also 'samples', 'models',
//                                   'benchmarks', 'audit', 'health')
//   store.peek('schema')            the cached value or undefined
//   store.record / store.source     the student currently loaded (shared by Predict,
//                                   Compare and Stress test); source = {id, title, actual} or null
//   store.setRecord(rec, source, origin)  replace it and emit 'record'
//   store.on('record', fn)          subscribe; returns an unsubscribe function
//   fieldIndex(schema)              Map field name -> field definition (+ group, short)

import { api } from './api.js';

const pending = new Map();
const values = new Map();
const listeners = new Map();
const SAVED = 'eduguard.record.v1';

export const store = {
  record: null,
  source: null,

  need(name, path = `/${name}`) {
    if (!pending.has(name)) {
      const p = api.get(path).then((value) => {
        values.set(name, value);
        return value;
      }).catch((err) => {
        pending.delete(name);
        throw err;
      });
      pending.set(name, p);
    }
    return pending.get(name);
  },

  peek(name) {
    return values.get(name);
  },

  refresh(name, path) {
    pending.delete(name);
    return this.need(name, path);
  },

  setRecord(record, source = null, origin = null) {
    this.record = { ...record };
    this.source = source;
    try {
      localStorage.setItem(SAVED, JSON.stringify({ record: this.record, source }));
    } catch { /* storage may be disabled */ }
    this.emit('record', { record: this.record, source, origin });
  },

  restore() {
    try {
      const saved = JSON.parse(localStorage.getItem(SAVED) || 'null');
      if (saved?.record && typeof saved.record === 'object') {
        this.record = saved.record;
        this.source = saved.source || null;
        return true;
      }
    } catch { /* ignore */ }
    return false;
  },

  on(event, fn) {
    if (!listeners.has(event)) listeners.set(event, new Set());
    listeners.get(event).add(fn);
    return () => listeners.get(event)?.delete(fn);
  },

  emit(event, payload) {
    listeners.get(event)?.forEach((fn) => {
      try {
        fn(payload);
      } catch (err) {
        console.error(err);
      }
    });
  },
};

export function fieldIndex(schema) {
  const map = new Map();
  for (const group of schema?.groups || []) {
    for (const field of group.fields) map.set(field.name, { ...field, group: group.group, short: group.short });
  }
  return map;
}

// Short human label for a raw UCI field, e.g. "Approved units (sem 2)".
export function fieldLabel(schema, name) {
  const field = fieldIndex(schema).get(name);
  if (!field) return name;
  // "Approved" is the dataset's word for a unit the student passed; say it plainly.
  const label = field.label === 'Approved units' ? 'Units passed' : field.label;
  if (name.startsWith('Curricular units 1st sem')) return `${label} (sem 1)`;
  if (name.startsWith('Curricular units 2nd sem')) return `${label} (sem 2)`;
  return field.label;
}
