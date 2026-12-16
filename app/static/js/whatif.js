// whatif.js: the rules for changing one student's details, shared by the easy and the expert
// version of the Predict screen. One change keeps the record consistent the way a real
// transcript is: passed units never exceed the exams taken, and the average grade is 0
// exactly when nothing was passed.

import { clamp } from './dom.js';

export const SEMS = ['1st', '2nd'];
export const semFields = (sem) => ({
  enrolled: `Curricular units ${sem} sem (enrolled)`,
  evaluations: `Curricular units ${sem} sem (evaluations)`,
  approved: `Curricular units ${sem} sem (approved)`,
  grade: `Curricular units ${sem} sem (grade)`,
});
export const AGE = 'Age at enrollment';
export const GRADE_RANGE = [10, 18.5]; // passing grades on the 0-20 scale, inside the training range of both semesters
export const AGE_RANGE = [17, 60];

export function toNumber(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v !== 'string') return null;
  const t = v.trim().replace(',', '.');
  if (t === '') return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

export function defaultGrade(fields, sem) {
  const median = fields.get(semFields(sem).grade)?.training?.median ?? 12;
  return clamp(Math.round(median * 2) / 2, GRADE_RANGE[0], GRADE_RANGE[1]);
}

export function withChange(fields, record, name, value) {
  const out = { ...record, [name]: value };
  for (const sem of SEMS) {
    const f = semFields(sem);
    if (name !== f.approved) continue;
    const evaluations = toNumber(out[f.evaluations]);
    if (evaluations === null || evaluations < value) out[f.evaluations] = value;
    const grade = toNumber(out[f.grade]);
    if (value === 0) out[f.grade] = 0;
    else if (!(grade > 0)) out[f.grade] = defaultGrade(fields, sem);
  }
  return out;
}

// Range, step, current value and whether it can be changed, for each what-if slider.
export function sliderDefs(record) {
  const defs = new Map();
  for (const sem of SEMS) {
    const f = semFields(sem);
    const enrolled = Math.max(0, Math.round(toNumber(record[f.enrolled]) ?? 0));
    const passed = toNumber(record[f.approved]);
    const grade = toNumber(record[f.grade]);
    defs.set(f.approved, { kind: 'passed', sem, min: 0, max: Math.max(enrolled, passed ?? 0, 1), step: 1, value: passed, enabled: enrolled > 0 || (passed ?? 0) > 0, enrolled });
    const lo = grade > 0 ? Math.min(GRADE_RANGE[0], Math.floor(grade * 2) / 2) : GRADE_RANGE[0];
    const hi = Math.max(GRADE_RANGE[1], Math.ceil((grade ?? 0) * 2) / 2);
    defs.set(f.grade, { kind: 'grade', sem, min: lo, max: hi, step: 0.5, value: grade, enabled: (passed ?? 0) > 0 });
  }
  const age = toNumber(record[AGE]);
  defs.set(AGE, { kind: 'age', min: Math.min(AGE_RANGE[0], age ?? AGE_RANGE[0]), max: Math.max(AGE_RANGE[1], age ?? 0), step: 1, value: age, enabled: age !== null });
  return defs;
}
