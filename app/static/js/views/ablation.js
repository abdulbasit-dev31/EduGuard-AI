// This is the expert version of the screen, always drawn with body.detail set, so .tech parts
// show and .simple-only twins do not. The easy version, the default, is js/easy/ablation.js.
//
// 05 Ablation study (Evidence): what each SG-FusionNet component contributes, measured
// by retraining the model without it, and where the deployed model still fails.
//
// Five variants, each trained with the same five seeds: (A) the full model and four
// lesions that each remove one component. Every delta on this screen is PAIRED:
// variant minus the full model trained with the SAME seed. Means, sds, seed counts and
// the paired t-test are all computed here from ablation.runs (one row per variant and
// seed). ablation.multiseed is only a fallback: it is rounded to 4 decimals, and
// rounding it again to 3 decimals flips last digits (C's Macro-F1 mean 0.0025 would
// print +0.003, D's Enrolled recall -0.0555 would print -0.056; the per-seed means
// print +0.002 and -0.055).
//
// Simple / Detailed: Simple (the default) shows the ablation chart (course item F4), one
// plain line per variant and the few numbers that matter. Everything needed for the viva
// (per-seed dots, sd, t-tests, every metric, the variant table, tuning, attention,
// SHAP, sources and long captions) carries .tech and shows in Detailed mode.
//
// Data: GET /benchmarks (ablation, validation_tuning, architecture_shapes, attention,
// failure_cases, failure_root_causes, models[proposed], classes, test_rows).
// GET /schema is optional and only supplies readable field and group names.
//
// URL parameters (combinable):
//   ?variant=A_full | B_no_attention | C_no_dense_fusion | D_plain_ce | E_no_semantic_groups  (or a letter A-E)
//   ?metric=macro_f1 | accuracy | roc_auc_ovr | pr_auc_ap | enrolled_recall | dropout_recall | enrolled_f1
//   ?case=1-5   highlight one failure case and scroll to it
// Keys A, B, C and E pick a variant while this screen is open. Plain D stays the global
// Simple / Detailed key on every screen, so variant D is Shift+D here.

import {
  h, s, mount, append, fmt, icon, tip, bindTip, alertBox, errorAlert, segmented, switchCtl,
  pageHead, classBadge, emptyState, skeleton, sortableTable, download, toCsv, isDetail,
  typingTarget, CLASSES, MODEL_SHORT, HEX, classColor, classSoft, modelColor, mix, clamp, pageTabs, reveal,
} from '../dom.js';
import { linear, niceTicks, chartSvg } from '../charts.js';
import { store, fieldIndex, fieldLabel } from '../store.js';

const METRICS = [
  { key: 'macro_f1', label: 'Macro-F1', word: 'Macro-F1' },
  { key: 'accuracy', label: 'Accuracy', word: 'accuracy' },
  { key: 'roc_auc_ovr', label: 'ROC-AUC', word: 'ROC-AUC' },
  { key: 'pr_auc_ap', label: 'PR-AUC', word: 'PR-AUC' },
  { key: 'enrolled_recall', label: 'Enrolled recall', word: 'Enrolled recall' },
  { key: 'dropout_recall', label: 'Dropout recall', word: 'Dropout recall' },
  { key: 'enrolled_f1', label: 'Enrolled F1', word: 'Enrolled F1' },
];
// The measures offered in Simple mode; the others stay one click away in Detailed mode.
const SIMPLE_METRICS = new Set(['macro_f1', 'accuracy', 'enrolled_recall', 'dropout_recall']);
const METRIC_HINT = {
  macro_f1: 'Overall score: the average F1 of the three outcomes, so the small Enrolled class counts as much as the others.',
  accuracy: 'Share of test students classified correctly.',
  enrolled_recall: 'Share of the students who were still enrolled that the model finds.',
  dropout_recall: 'Share of the real dropouts that the model catches.',
};
const VAL_METRIC = { key: 'val_macro_f1', label: 'Val Macro-F1', word: 'validation Macro-F1' };
const METRIC = Object.fromEntries([...METRICS, VAL_METRIC].map((m) => [m.key, m]));

// The diagram's blocks. Which variant removes which block is derived from the variant
// flags (use_attention, use_dense_branch, grouping, loss), not from its name. `what` is
// the plain one-line description of the lesion, `role` what the block does.
const BLOCKS = {
  tokenizer: {
    name: 'Semantic-group tokenizer', noun: 'the semantic feature grouping', short: 'No feature groups',
    what: 'Inputs are cut into chunks in column order instead of grouped by meaning.',
    role: 'Sorts the input fields into groups by meaning and turns each group into one token.',
  },
  attention: {
    name: 'Multi-head self-attention', noun: 'multi-head self-attention', short: 'No attention',
    what: 'Self-attention is swapped for a fixed mixer.',
    role: 'Lets each group of fields weigh the other groups before the decision.',
  },
  dense: {
    name: 'Residual dense branch', noun: 'the residual dense branch and fusion gate', short: 'No dense branch',
    what: 'The dense branch and its fusion gate are removed.',
    role: 'A plain neural network that reads all fields at once, beside the attention branch.',
  },
  gate: {
    name: 'Fusion gate', noun: 'the fusion gate', short: 'No gate',
    what: 'The fusion gate is removed.',
    role: 'Blends the attention branch and the dense branch, student by student.',
  },
  loss: {
    name: 'Class-balanced focal loss', noun: 'the class-balanced focal loss', short: 'Plain loss',
    what: 'Trained with ordinary cross-entropy: no extra weight for rare outcomes.',
    role: 'Gives the rarer outcomes more weight during training. Not used when predicting.',
  },
};
const REF_TEXT = { short: 'Full model', what: 'Nothing removed: every other variant is compared with it.' };
// Plain wording for a consistent change in one class recall (the "also" line).
const RECALL_PLAIN = {
  dropout_recall: { less: 'catches fewer real dropouts', more: 'catches more real dropouts' },
  enrolled_recall: { less: 'finds fewer students who are still enrolled', more: 'finds more students who are still enrolled' },
};
const TUNE_HP = [
  { key: 'token_dim', sym: 'd', name: 'Token width d' },
  { key: 'dropout', sym: 'p', name: 'Dropout p' },
  { key: 'focal_gamma', sym: 'γ', name: 'Focal γ' },
  { key: 'class_balance_beta', sym: 'β', name: 'Class-balance β' },
];
const SINGLE_SEED = 42;          // ablation.seed42 holds the runs trained with this seed
const EPS = 1e-9;
const NEGATIVE = '#8794a3';      // "pushes away" grey-blue, as on screen 01
const DENSE = '#c4ab82';         // dense-branch sand, as in screen 01's gate strip

const S = {
  b: null, schema: null, fields: null, M: null, arch: null, pm: null, classes: CLASSES,
  variant: null, metric: 'macro_f1',
  tableMode: 'mean', tableDelta: false, noise: true, tuneView: 'grid', attnMode: 'share',
  pair: null, focusCase: null,
};
const el = { blocks: new Map(), callouts: new Map(), wires: {}, cmCells: new Map(), tuneCells: [], vrows: new Map() };
const ch = { rows: new Map() };
const statCache = new Map();
let ctxRef = null;

// ------------------------------------------------------------------ statistics
const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const avg = (xs) => (xs.length ? xs.reduce((a, x) => a + x, 0) / xs.length : null);
function sdev(xs) {
  if (xs.length < 2) return null;
  const m = avg(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1));
}

// Two-sided p-value of Student's t via the regularised incomplete beta function
// (Lanczos log-gamma, Lentz continued fraction). Checked against t tables:
// t = 2.776 with 4 degrees of freedom gives p = 0.050, t = 2.132 gives p = 0.100.
function logGamma(x) {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  const z = x - 1;
  let a = c[0];
  const t = z + 7.5;
  for (let i = 1; i < 9; i += 1) a += c[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}

function betaCf(a, b, x) {
  const TINY = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let out = d;
  for (let m = 1; m <= 300; m += 1) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    out *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const step = d * c;
    out *= step;
    if (Math.abs(step - 1) < 3e-14) break;
  }
  return out;
}

function betaInc(a, b, x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? (front * betaCf(a, b, x)) / a : 1 - (front * betaCf(b, a, 1 - x)) / b;
}

function tTwoSided(t, df) {
  if (!Number.isFinite(t)) return 0;
  return betaInc(df / 2, 0.5, df / (df + t * t));
}

// ------------------------------------------------------------------ data model
function lesionsOf(spec, ref) {
  const out = [];
  if (spec.grouping !== ref.grouping) out.push('tokenizer');
  if (ref.use_attention && spec.use_attention === false) out.push('attention');
  if (ref.use_dense_branch && spec.use_dense_branch === false) out.push('dense', 'gate');
  if (spec.loss !== ref.loss) out.push('loss');
  return out;
}

function buildModel(b) {
  const ab = b?.ablation;
  const specs = ab?.variants || [];
  if (!specs.length) return null;
  const refSpec = specs.find((v) => /nothing/i.test(v.removed || '')) || specs[0];
  const seed42 = new Map((ab.seed42 || []).map((r) => [r.variant, r]));
  const multi = new Map((ab.multiseed || []).map((r) => [r.variant, r]));
  const runs = ab.runs || [];
  const runsBy = new Map();
  for (const r of runs) {
    if (!runsBy.has(r.variant)) runsBy.set(r.variant, new Map());
    runsBy.get(r.variant).set(r.seed, r);
  }
  const seeds = [...new Set(runs.map((r) => r.seed))].sort((x, y) => x - y);
  const variants = specs.map((spec) => {
    const label = spec.label || spec.variant;
    const letter = (/^\((\w)\)/.exec(label) || [])[1] || spec.variant.charAt(0).toUpperCase();
    const removed = spec.removed || '';
    const kind = /^(\w+):\s*/.exec(removed);
    const what = kind ? removed.slice(kind[0].length) : removed;
    const replacement = (/(?:replaced by|reverted to)\s+(.+?)\.?$/i.exec(what) || [])[1] || null;
    const vRuns = runsBy.get(spec.variant) || new Map();
    const lesion = spec === refSpec ? [] : lesionsOf(spec, refSpec);
    return {
      key: spec.variant, spec, letter, label,
      name: label.replace(/^\(\w\)\s*/, ''),
      kind: kind ? kind[1] : null,
      what,
      replacement,
      replacementShort: replacement ? replacement.replace(/^(a|an|the)\s+/i, '') : null,
      lesion,
      primary: lesion[0] || null,
      isRef: spec === refSpec,
      params: num(seed42.get(spec.variant)?.params) ?? num(vRuns.values().next().value?.params),
      seed42: seed42.get(spec.variant) || null,
      multi: multi.get(spec.variant) || null,
      runs: vRuns,
    };
  });
  return { variants, byKey: new Map(variants.map((v) => [v.key, v])), ref: variants.find((v) => v.isRef), seeds };
}

// Paired statistics of one variant on one metric, from the per-seed runs (multiseed only
// when the runs are missing; see the note at the top of the file).
function stat(v, m) {
  const id = `${v.key}|${m}`;
  if (statCache.has(id)) return statCache.get(id);
  const M = S.M;
  const ms = v.multi || {};
  const per = [];
  for (const seed of M.seeds) {
    const a = M.ref.runs.get(seed);
    const r = v.runs.get(seed);
    if (!a || !r || num(a[m]) == null || num(r[m]) == null) continue;
    per.push({ seed, value: r[m], ref: a[m], delta: r[m] - a[m], run: r, refRun: a });
  }
  const values = per.map((p) => p.value);
  const deltas = per.map((p) => p.delta);
  const paired = per.length >= 2;
  const st = {
    m, v, per, isRef: v.isRef,
    n: per.length || num(ms.seeds) || 0,
    absMean: paired ? avg(values) : num(ms[`${m}_mean`]) ?? avg(values),
    absSd: paired ? sdev(values) : num(ms[`${m}_std`]),
    mean: v.isRef ? 0 : paired ? avg(deltas) : num(ms[`delta_${m}_mean`]),
    sd: v.isRef ? 0 : paired ? sdev(deltas) : num(ms[`delta_${m}_std`]),
    below: v.isRef ? 0 : paired ? deltas.filter((d) => d < -EPS).length : num(ms[`seeds_below_A_${m}`]) ?? 0,
    above: paired ? deltas.filter((d) => d > EPS).length : null,
    ties: 0,
    seed42: v.isRef ? 0 : num(v.seed42?.[`delta_${m}`]),
    seed42Abs: num(v.seed42?.[m]),
    min: values.length ? Math.min(...values) : null,
    max: values.length ? Math.max(...values) : null,
    t: null,
    p: null,
  };
  if (per.length) st.ties = per.length - deltas.filter((d) => d < -EPS).length - st.above;
  if (!v.isRef && deltas.length >= 2) {
    const mu = avg(deltas);
    const sd = sdev(deltas);
    if (sd > 0) {
      st.t = mu / (sd / Math.sqrt(deltas.length));
      st.p = tTwoSided(st.t, deltas.length - 1);
    }
  }
  statCache.set(id, st);
  return st;
}

const isSig = (st) => st.p != null && st.p < 0.05;
// At least n - 1 of n seeds move the same way as the mean.
function consistent(st) {
  if (st.isRef || st.mean == null) return false;
  return (st.mean < -EPS && st.below >= st.n - 1) || (st.mean > EPS && (st.above ?? 0) >= st.n - 1);
}

// Detailed verdict (statistical wording).
function verdict(st) {
  if (st.isRef) return 'Reference';
  if (st.mean == null || st.n < 2) return 'Not enough seeds';
  const drop = st.mean < -EPS;
  if (isSig(st)) return drop ? 'Significant drop' : 'Significant gain';
  if (drop && st.below >= st.n - 1) return `Lower on ${st.below} of ${st.n} seeds, not significant`;
  if (!drop && st.mean > EPS && (st.above ?? 0) >= st.n - 1) return `Higher on ${st.above} of ${st.n} seeds, not significant`;
  return 'Within seed noise';
}

// Simple verdict: what happened, in plain words, never stronger than the t-test allows.
function plainVerdict(st) {
  if (st.isRef || st.mean == null || st.n < 2) return '';
  const lower = st.below;
  const higher = st.above ?? 0;
  if (isSig(st)) return st.mean < 0 ? `Lower in ${lower} of ${st.n} runs; statistically significant.` : `Higher in ${higher} of ${st.n} runs; statistically significant.`;
  if (st.mean < -EPS && lower >= st.n - 1) return `Lower in ${lower} of ${st.n} runs, but not statistically significant.`;
  if (st.mean > EPS && higher >= st.n - 1) return `Higher in ${higher} of ${st.n} runs, but not statistically significant.`;
  return `No clear change: ${lower} ${lower === 1 ? 'run' : 'runs'} lower, ${higher} higher${st.ties ? `, ${st.ties} tied` : ''}.`;
}

// The short line under each chart row (Simple).
function chartSub(st) {
  if (st.mean == null) return 'no paired runs';
  if (st.mean < -EPS && (isSig(st) || st.below >= st.n - 1)) return `lower in ${st.below} of ${st.n} runs`;
  if (st.mean > EPS && (isSig(st) || (st.above ?? 0) >= st.n - 1)) return `higher in ${st.above} of ${st.n} runs`;
  return 'no clear change';
}

// Biggest consistent change in a class recall other than the plotted metric. Drops come
// first, because a drop is what a removed component was contributing.
function sideEffect(v) {
  const cands = Object.keys(RECALL_PLAIN).filter((k) => k !== S.metric).map((k) => stat(v, k)).filter((o) => o.n >= 2 && consistent(o));
  const drops = cands.filter((o) => o.mean < 0).sort((a, b) => a.mean - b.mean);
  const gains = cands.filter((o) => o.mean > 0).sort((a, b) => b.mean - a.mean);
  const o = drops[0] || gains[0];
  if (!o) return null;
  const down = o.mean < 0;
  return h('div.ab-vd-fx',
    `Also ${RECALL_PLAIN[o.m][down ? 'less' : 'more']}: `,
    h('b.mono', `${METRIC[o.m].label} ${signed3(o.mean)}`),
    `, ${down ? 'lower' : 'higher'} in ${down ? o.below : o.above} of ${o.n} runs.`);
}

// Is any lesion x test-metric difference significant? (Feeds the honest note.)
function significance() {
  const lesions = S.M.variants.filter((v) => !v.isRef);
  let tests = 0;
  let sig = 0;
  let best = null;
  for (const v of lesions) {
    for (const m of METRICS) {
      const st = stat(v, m.key);
      if (st.p == null) continue;
      tests += 1;
      if (st.p < 0.05) sig += 1;
      if (!best || st.p < best.p) best = { p: st.p, v, m };
    }
  }
  return { tests, sig, best, lesions: lesions.length, n: S.M.seeds.length };
}

function archInfo(b) {
  const rows = b.ablation?.architecture_shapes || b.architecture_shapes || [];
  const pick = (re) => rows.filter((r) => re.test(r.stage || ''));
  const total = (re) => {
    const hit = pick(re);
    return hit.length ? hit.reduce((a, r) => a + (num(r.params) || 0), 0) : null;
  };
  const stage = (name) => rows.find((r) => r.stage === name) || null;
  const dims = (name) => [...String(stage(name)?.operation || '').matchAll(/->\s*(\d+)/g)].map((x) => Number(x[1]));
  const blockIds = new Set(pick(/^Block\s+\d+/i).map((r) => /^Block\s+(\d+)/i.exec(r.stage)[1]));
  const tokens = /\[B,\s*(\d+),\s*(\d+)\]/.exec(stage('Tokens')?.output_shape || '');
  const params = {
    tokenizer: total(/^(Tokenizer|Tokens|CLS)/i),
    attention: total(/^(Block|Readout)/i),
    dense: total(/^Dense/i),
    gate: total(/^Fusion gate/i),
    head: total(/^Head/i),
  };
  const all = Object.values(params);
  return {
    rows, params, stage,
    blocks: blockIds.size || null,
    heads: Number((/(\d+)\s*heads/i.exec(pick(/MHSA/i)[0]?.operation || '') || [])[1]) || null,
    groups: tokens ? Number(tokens[1]) : null,
    width: tokens ? Number(tokens[2]) : null,
    stem: dims('Dense stem')[0] || null,
    hidden: dims('Dense residual')[0] || null,
    proj: dims('Dense projection')[0] || null,
    sum: all.every((p) => p != null) ? all.reduce((a, p) => a + p, 0) : null,
  };
}

// Cross-validation of the final training (src/crossval_final.py); the test split is not used.
function finalTraining(t) {
  const trees = (t.classical || []).map((r) => `${r.model} ${fmt.num(r.macro_f1, 3)} Macro-F1, ${fmt.num(r.accuracy, 3)} accuracy`).join('; ');
  const rows = t.cross_validation;
  const top = (key) => Math.max(...rows.map((r) => r[key]));
  const metric = (key, label) => ({
    key: `${key}_mean`, label, align: 'r',
    render: (r) => h('span.mono', { class: r[`${key}_mean`] === top(`${key}_mean`) ? 'ab-strong' : null }, `${fmt.num(r[`${key}_mean`], 3)} ± ${fmt.num(r[`${key}_std`], 3)}`),
  });
  return h('section.panel.flush.tech',
    h('header.panel-head', h('div', h('h3.panel-title', 'What the final training adds'),
      h('div.panel-sub', `Five-fold cross-validation on the ${fmt.int(t.students)} training and validation students; the test split is not used`))),
    h('div.panel-body', sortableTable({
      compact: true, rows, rowClass: (r) => (r.model === t.after ? 'ours' : null),
      columns: [
        { key: 'model', label: 'Model and training', render: (r) => r.model },
        metric('macro_f1', 'Macro-F1'), metric('accuracy', 'Accuracy'), metric('roc_auc_ovr', 'ROC-AUC'), metric('enrolled_recall', 'Enrolled recall'),
        { key: 'final_better_macro_f1', label: 'Final wins', align: 'r', title: 'Runs in which the final model has the higher Macro-F1', render: (r) => h('span.mono', r.model === t.after ? '—' : `${r.final_better_macro_f1}/${r.runs}`) },
      ],
    })),
    h('footer.panel-foot', h('p.small.muted', `Mean ± sd over 4 seeds of 5 folds. “Progress” adds ${t.progress_features.length} ratios such as units passed divided by units taken; “avg” keeps a running average of the weights; “final” also learns from ${t.teachers} teacher networks. The last row gives the MLP the same three extras as a control.${trees ? ` For reference, classical methods on the same folds: ${trees}.` : ''} Source: experiments/final_cross_validation.csv, final_classical_reference.csv.`)));
}

// ------------------------------------------------------------------ small helpers
const signed3 = (x) => fmt.signed(x, 3);
// Hyper-parameter levels print exactly as exported (fmt.value would round 0.999 to 1).
const lvl = (v) => (typeof v === 'number' && Number.isFinite(v) ? String(v) : fmt.value(v));
const abs3 = (x) => fmt.num(Math.abs(x), 3);
function fmtP(p) {
  if (p == null) return '—';
  if (p < 0.001) return '< 0.001';
  return p < 0.01 ? p.toFixed(3) : p.toFixed(2);
}
const pText = (p) => (p == null ? 'p not defined' : p < 0.001 ? 'p < 0.001' : `p = ${fmtP(p)}`);
const signedInt = (x) => (x == null ? '—' : `${x > 0 ? '+' : x < 0 ? '−' : '±'}${fmt.int(Math.abs(x))}`);
const pct0 = (x) => `${Math.round(x * 100)}%`;
function ordinalWord(rank, n) {
  if (rank === 1) return 'lowest';
  if (rank === n) return 'highest';
  const sfx = rank % 10 === 2 && rank !== 12 ? 'nd' : rank % 10 === 3 && rank !== 13 ? 'rd' : 'th';
  return `${rank}${sfx} lowest`;
}
function seedRange(seeds) {
  if (!seeds.length) return '';
  const contiguous = seeds.every((x, i) => i === 0 || x === seeds[i - 1] + 1);
  return contiguous && seeds.length > 2 ? `${seeds[0]}–${seeds[seeds.length - 1]}` : seeds.join(', ');
}
function wrap(text, max) {
  const lines = [];
  let line = '';
  for (const word of String(text).split(/\s+/)) {
    if (line && `${line} ${word}`.length > max) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  return lines;
}
function guard(what, fn) {
  try {
    return fn();
  } catch (err) {
    console.error(err);
    return alertBox({ kind: 'error', title: `${what} could not be drawn`, message: err?.message || String(err) });
  }
}
// Caption with a short plain sentence (Simple) and the full text, figure number and
// source (Detailed). Without a plain sentence the whole caption is Detailed-only.
function cap(fig, plain, full, source, { label = 'Fig.' } = {}) {
  return h(`div.caption${plain ? '' : '.tech'}`,
    fig != null && h('span.fig', `${label} ${fig}`),
    plain && h('span.simple-only', plain),
    h('span.tech', full),
    source && h('div.source', `source: ${source}`));
}
// Calm outline tag (sentence case, no fill).
const abTag = (text, title) => h('span.ab-tag', { title: title || null }, text);
function letterBadge(v) {
  return h(`span.ab-letter${v.isRef ? '.ref' : ''}`, { 'aria-hidden': 'true' }, v.letter);
}
function letterSvg(v, cx, cy) {
  return s('g', { 'aria-hidden': 'true' },
    s('circle', { cx, cy, r: 8.5, class: v.isRef ? 'ab-lt ref' : 'ab-lt' }),
    s('text', { x: cx, y: cy + 3.8, 'text-anchor': 'middle', class: v.isRef ? 'ab-lt-t ref' : 'ab-lt-t' }, v.letter));
}
function groupName(short) {
  const g = (S.schema?.groups || []).find((x) => x.short === short);
  return g ? g.group : short;
}
function featureLabel(name) {
  return S.schema ? fieldLabel(S.schema, name) : name;
}
function optionLabel(name, code) {
  const field = S.fields?.get(name);
  const opt = field?.options?.find((o) => o.code === code);
  return opt ? opt.label : fmt.value(code);
}
function currentVariant() {
  return S.M.byKey.get(S.variant) || S.M.ref;
}
const capitalise = (text) => (text ? text.charAt(0).toUpperCase() + text.slice(1) : '');
function kindLabel(v) {
  if (!v.kind) return '';
  const k = v.kind.toLowerCase();
  return k === 'primary' || k === 'secondary' ? `${k} component` : k;
}
// Short name and plain one-line description of a variant.
const shortName = (v) => (v.isRef ? REF_TEXT.short : BLOCKS[v.primary]?.short || v.name);
const plainWhat = (v) => (v.isRef ? REF_TEXT.what : BLOCKS[v.primary]?.what || `${capitalise(v.what)}.`);
// One sentence on what the variant changes, from ablation.variants[].removed (Detailed).
function describe(v, { short = false } = {}) {
  if (v.isRef) return short ? 'Nothing removed (reference)' : 'Nothing removed. Each lesion is compared with this model trained with the same seed.';
  let text = v.replacement ? `${capitalise(v.what)}.` : `${capitalise(v.what)} removed.`;
  if (!short && v.lesion.includes('gate')) text += ' The attention readout then feeds the classifier directly.';
  return text;
}
// Table headers: keep hyphenated names on one line (non-breaking hyphen).
const keepHyphens = (text) => String(text).replace(/-/g, '‑');
const nearlyEqual = (a, b, tol = 6e-5) => num(a) != null && num(b) != null && Math.abs(a - b) <= tol;
// True when the seed-42 run of the full model is the checkpoint this server serves.
function refIsDeployed() {
  const ref = S.M.ref.seed42;
  return Boolean(S.pm && ref && nearlyEqual(S.pm.metrics?.macro_f1, ref.macro_f1) && nearlyEqual(S.pm.metrics?.accuracy, ref.accuracy));
}
function onActivate(node, fn) {
  node.addEventListener('click', fn);
  node.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fn();
    }
  });
}

// Seed-by-seed dots: filled = below the full model, hollow = above, grey = tied.
// Hovering reveals each seed's paired change.
function seedDots(st, r = 4) {
  const n = st.per.length;
  const W = Math.max(1, n * (2 * r + 3));
  const svg = s('svg', { viewBox: `0 0 ${W} ${2 * r + 2}`, width: W, height: 2 * r + 2, class: 'ab-seeddots', role: 'img', 'aria-label': `${st.below} of ${st.n} runs below the full model` });
  st.per.forEach((p, i) => {
    const cls = p.delta < -EPS ? 'below' : p.delta > EPS ? 'above' : 'tie';
    append(svg, s('circle', { cx: r + 1 + i * (2 * r + 3), cy: r + 1, r, class: cls }));
  });
  bindTip(svg, () => h('div',
    h('b', `${METRIC[st.m].label}, run by run`),
    st.per.map((p) => h('div.mono', `seed ${p.seed}  ${fmt.signed(p.delta, 4)}`)),
    h('div.small', 'Filled: below the full model. Hollow: above. Grey: tied.')));
  return svg;
}

// ------------------------------------------------------------------ lesion diagram
const L = {
  W: 540, H: 312,
  input: { x: 2, y: 98, w: 66, h: 72 },
  tokenizer: { x: 90, y: 14, w: 128, h: 104 },
  attention: { x: 236, y: 14, w: 128, h: 104 },
  dense: { x: 90, y: 172, w: 274, h: 58 },
  gate: { cx: 400, cy: 134, r: 18 },
  head: { x: 436, y: 107, w: 102, h: 54 },
  loss: { x: 428, y: 184, w: 110, h: 72 },
  callout: {
    tokenizer: { x: 90, y: 125, w: 244, h: 40, ax: 154, from: 118 },
    attention: { x: 120, y: 125, w: 244, h: 40, ax: 300, from: 118 },
    dense: { x: 90, y: 239, w: 274, h: 40, ax: 227, from: 230 },
    loss: { x: 296, y: 268, w: 242, h: 40, ax: 483, from: 256 },
  },
  replace: {
    tokenizer: { x: 154, y: 76 },
    attention: { x: 300, y: 76 },
    dense: { x: 300, y: 197 },
    loss: { x: 483, y: 237 },
  },
};

const t = (x, y, text, cls, attrs = {}) => s('text', { x, y, class: cls || null, ...attrs }, text);
const mid = { 'text-anchor': 'middle' };

function blockTip(key) {
  const info = BLOCKS[key];
  const a = S.arch;
  const remover = S.M.variants.find((v) => v.lesion.includes(key));
  const removedNow = currentVariant().lesion.includes(key);
  const op = {
    tokenizer: a.groups && a.width ? `Each of the ${a.groups} semantic feature groups becomes one ${a.width}-d token; a learnable CLS token is prepended.` : null,
    attention: a.blocks && a.heads ? `${a.blocks} pre-LN Transformer blocks with ${a.heads} heads mix the tokens; the CLS token is read out.` : null,
    dense: a.stem ? `A residual MLP on the full encoded row (${a.stage('Dense stem')?.operation || ''}), projected to ${a.proj || ''}-d.` : null,
    gate: a.stage('Fusion gate')?.operation || null,
    loss: 'Reweights classes by their effective number of samples and down-weights easy examples. Used in training only.',
  }[key];
  return h('div',
    h('b', info.name),
    h('div.simple-only', info.role),
    op && h('div.tech', op),
    a.params[key] != null && h('div.mono.tech', `${fmt.int(a.params[key])} parameters`),
    remover && h('div.tech', { style: { marginTop: '4px' } }, `Variant ${remover.letter}: ${remover.what}.`),
    h('div.small', { style: { marginTop: '4px', opacity: 0.8 } }, removedNow ? 'Click to put it back (variant A).' : remover ? `Click to remove it (variant ${remover.letter}).` : ''));
}

function diagramBlock(key, shape, children, { removable = true, dashed = false } = {}) {
  const g = s('g.ab-block', { 'data-block': key });
  if (shape.r) {
    append(g, s('circle.box', { cx: shape.cx, cy: shape.cy, r: shape.r }));
  } else {
    append(g, s('rect.box', { x: shape.x, y: shape.y, width: shape.w, height: shape.h, rx: 5, class: dashed ? 'dashed' : null }));
  }
  const removableHere = removable && S.M.variants.some((v) => v.lesion.includes(key));
  if (removableHere) {
    // The strike sits under the text; removed text gets a paper halo so it stays legible.
    const k = shape.r ? shape.r * 0.72 : 0;
    const line = shape.r
      ? { x1: shape.cx - k, y1: shape.cy + k, x2: shape.cx + k, y2: shape.cy - k }
      : { x1: shape.x + 6, y1: shape.y + shape.h - 6, x2: shape.x + shape.w - 6, y2: shape.y + 6 };
    append(g, s('line.strike', line));
  }
  append(g, children);
  if (removableHere) {
    append(g, s('g.replacement', { 'aria-hidden': 'true' }));
    g.classList.add('clickable');
    g.setAttribute('tabindex', '0');
    g.setAttribute('role', 'button');
    g.setAttribute('aria-label', `${BLOCKS[key].name}: show the variant without it`);
    g.setAttribute('aria-pressed', 'false');
    onActivate(g, () => {
      tip.hide();
      if (currentVariant().lesion.includes(key)) setVariant(S.M.ref.key);
      else {
        const target = S.M.variants.find((v) => v.lesion.includes(key));
        if (target) setVariant(target.key);
      }
    });
    bindTip(g, () => blockTip(key));
    el.blocks.set(key, g);
  }
  return g;
}

function buildDiagram() {
  const a = S.arch;
  const svg = s('svg', { viewBox: `0 0 ${L.W} ${L.H}`, class: 'ab-lesion ab-svg', role: 'group', 'aria-label': 'SG-FusionNet block diagram. Blocks that a variant removes are clickable.' });
  const marker = (id, cls) => s('marker', { id, viewBox: '0 0 8 8', refX: 7.2, refY: 4, markerWidth: 7, markerHeight: 7, markerUnits: 'userSpaceOnUse', orient: 'auto' },
    s('path', { d: 'M0,0.6 L8,4 L0,7.4 z', class: cls }));
  append(svg, s('defs', marker('ab-arr', 'ab-arrow'), marker('ab-arr-off', 'ab-arrow off'), marker('ab-arr-on', 'ab-arrow on')));

  // wires first, blocks on top
  const wire = (id, d, arrow = true, extra = '') => {
    const p = s('path', { d, class: `ab-wire ${extra}`.trim(), 'marker-end': arrow ? 'url(#ab-arr)' : null });
    el.wires[id] = p;
    return p;
  };
  const tk = L.tokenizer;
  const at = L.attention;
  const dn = L.dense;
  const gt = L.gate;
  const hd = L.head;
  const ls = L.loss;
  const ymTop = tk.y + tk.h / 2 - 18;
  const ymDense = dn.y + dn.h / 2;
  append(svg,
    wire('trunk', `M68,${gt.cy} H80 M80,${ymTop} V${ymDense}`, false),
    wire('inTok', `M80,${ymTop} H${tk.x - 1}`),
    wire('inDense', `M80,${ymDense} H${dn.x - 1}`),
    wire('tokAtt', `M${tk.x + tk.w},${ymTop} H${at.x - 1}`),
    wire('attGate', `M${at.x + at.w},${ymTop} H${gt.cx} V${gt.cy - gt.r - 1}`),
    wire('denseGate', `M${dn.x + dn.w},${ymDense} H${gt.cx} V${gt.cy + gt.r + 1}`),
    wire('gateHead', `M${gt.cx + gt.r},${gt.cy} H${hd.x - 1}`),
    wire('headLoss', `M${hd.x + hd.w / 2},${hd.y + hd.h} V${ls.y - 1}`, true, 'train'));
  el.bypass = s('path', { d: `M${at.x + at.w},${ymTop} H${hd.x - 12} V${hd.y + 12} H${hd.x - 1}`, class: 'ab-bypass', 'marker-end': 'url(#ab-arr-on)' });
  append(svg, el.bypass,
    s('g.ab-zlabel.tech', { 'data-branch': 'attention' }, t(at.x + at.w + 8, ymTop - 6, 'z', 't-math'), t(at.x + at.w + 15, ymTop - 3, 'att', 't-sub')),
    s('g.ab-zlabel.tech', { 'data-branch': 'dense' }, t(dn.x + dn.w + 8, ymDense - 6, 'z', 't-math'), t(dn.x + dn.w + 15, ymDense - 3, 'dense', 't-sub')));

  // input
  const ip = L.input;
  const icx = ip.x + ip.w / 2;
  append(svg, s('g.ab-block.fixed',
    s('rect.box', { x: ip.x, y: ip.y, width: ip.w, height: ip.h, rx: 5 }),
    t(icx, ip.y + 19, 'Student', 't-title sm', mid),
    t(icx, ip.y + 35, S.b.dataset?.raw_features != null ? `${S.b.dataset.raw_features} fields` : 'raw fields', 't-small', mid),
    t(icx, ip.y + 50, 'encoded', 't-small', mid),
    a.stage('Input')?.output_shape && t(icx, ip.y + 64, a.stage('Input').output_shape, 't-mono tech', mid)));

  // tokenizer
  const nGroups = a.groups || S.b.attention?.groups?.length || 0;
  const tcx = tk.x + tk.w / 2;
  const tokW = 9.5;
  const tokGap = 2.4;
  const tokTotal = (nGroups + 1) * tokW + nGroups * tokGap;
  const tx0 = tcx - tokTotal / 2;
  append(svg, diagramBlock('tokenizer', tk, [
    t(tcx, tk.y + 21, 'Semantic-group', 't-title', mid),
    t(tcx, tk.y + 37, 'tokenizer', 't-title', mid),
    s('g.detail',
      [...Array(nGroups + 1)].map((_, i) => s('rect', { x: tx0 + i * (tokW + tokGap), y: tk.y + 49, width: tokW, height: tokW, rx: 1.6, class: i === 0 ? 'ab-tok cls' : 'ab-tok' })),
      nGroups ? t(tcx, tk.y + 76, `${nGroups} feature groups`, 't-small simple-only', mid) : null,
      t(tcx, tk.y + 74, nGroups ? `CLS + ${nGroups} group tokens` : 'CLS + group tokens', 't-small tech', mid),
      a.stage('CLS')?.output_shape && t(tcx, tk.y + 88, a.stage('CLS').output_shape, 't-mono tech', mid),
      a.params.tokenizer != null && t(tcx, tk.y + 100, `${fmt.int(a.params.tokenizer)} params`, 't-small faint tech', mid)),
  ]));

  // attention
  const acx = at.x + at.w / 2;
  const dotsX = [-32, -16, 0, 16, 32].map((dx) => acx + dx);
  const arcY = at.y + 66;
  const arcs = [[0, 2], [0, 4], [1, 3], [2, 4], [1, 4]].map(([i, j]) => {
    const x1 = dotsX[i];
    const x2 = dotsX[j];
    return s('path', { d: `M${x1},${arcY} Q${(x1 + x2) / 2},${arcY - 5 - (j - i) * 3.2} ${x2},${arcY}`, class: 'ab-arc' });
  });
  append(svg, diagramBlock('attention', at, [
    t(acx, at.y + 21, 'Multi-head', 't-title', mid),
    t(acx, at.y + 37, 'self-attention', 't-title', mid),
    s('g.detail',
      arcs,
      dotsX.map((x) => s('circle', { cx: x, cy: arcY, r: 2.2, class: 'ab-arcdot' })),
      t(acx, at.y + 84, a.blocks && a.heads ? `${a.blocks} blocks · ${a.heads} heads` : 'Transformer blocks', 't-small tech', mid),
      a.params.attention != null && t(acx, at.y + 100, `${fmt.int(a.params.attention)} params`, 't-small faint tech', mid)),
  ]));

  // dense branch with a small layer-width glyph (widths parsed from the architecture table)
  const widths = [a.stem, a.hidden, a.stem, a.proj].filter(Boolean);
  const glyph = [];
  if (widths.length === 4) {
    const maxW = Math.max(...widths);
    const gx = dn.x + dn.w - 92;
    const gyMid = dn.y + dn.h / 2;
    widths.forEach((w, i) => {
      const hgt = 6 + (w / maxW) * 30;
      glyph.push(s('rect', { x: gx + i * 20, y: gyMid - hgt / 2, width: 8, height: hgt, rx: 1.5, class: 'ab-layer' }));
    });
    glyph.push(s('path', { d: `M${gx + 4},${gyMid - 21} Q${gx + 24},${gyMid - 33} ${gx + 44},${gyMid - 21}`, class: 'ab-skip' }));
    glyph.push(t(gx + 76, gyMid + 4, `→${a.proj}`, 't-mono tech', {}));
  }
  append(svg, diagramBlock('dense', dn, [
    t(dn.x + 12, dn.y + 21, 'Residual dense branch', 't-title', {}),
    s('g.detail',
      t(dn.x + 12, dn.y + 38, 'reads all fields at once', 't-small simple-only', {}),
      t(dn.x + 12, dn.y + 37, 'stem · residual MLP · projection', 't-small tech', {}),
      a.params.dense != null && t(dn.x + 12, dn.y + 51, `${fmt.int(a.params.dense)} params`, 't-small faint tech', {}),
      glyph),
  ]));

  // gate
  append(svg, diagramBlock('gate', gt, [
    t(gt.cx, gt.cy + 5, 'g', 't-math big', mid),
    t(gt.cx + 7, gt.cy + gt.r + 19, 'fusion gate', 't-small', {}),
  ]));

  // head (never removed)
  const hcx = hd.x + hd.w / 2;
  const headG = s('g.ab-block.fixed',
    s('rect.box', { x: hd.x, y: hd.y, width: hd.w, height: hd.h, rx: 5 }),
    t(hcx, hd.y + 19, 'Classifier', 't-title', mid),
    S.classes.map((c, i) => s('rect', { x: hcx - 22 + i * 16, y: hd.y + 27, width: 12, height: 9, rx: 1.5, style: { fill: classColor(c) } })),
    a.stage('Output')?.output_shape && t(hcx, hd.y + 48, `softmax ${a.stage('Output').output_shape}`, 't-mono tech', mid));
  bindTip(headG, () => h('div', h('b', 'Classifier'), h('div.simple-only', `Turns the result into a probability for each outcome (${S.classes.join(', ')}).`),
    h('div.tech', a.stage('Head')?.operation || ''), a.params.head != null && h('div.mono.tech', `${fmt.int(a.params.head)} parameters`), h('div.small', 'Kept in every variant.')));
  append(svg, headG);

  // loss (training only)
  const lcx = ls.x + ls.w / 2;
  append(svg, diagramBlock('loss', ls, [
    t(lcx, ls.y + 18, 'Class-balanced', 't-title sm', mid),
    t(lcx, ls.y + 32, 'focal loss', 't-title sm', mid),
    s('g.detail', t(lcx, ls.y + 54, 'training only', 't-small italic', mid)),
  ], { dashed: true }));

  // callouts: the selected lesion's numbers, next to the struck block
  for (const [key, box] of Object.entries(L.callout)) {
    if (!el.blocks.has(key)) continue;
    const g = s('g.ab-callout', { 'aria-hidden': 'true' },
      s('line.lead', { x1: box.ax, x2: box.ax, y1: box.from + 1, y2: box.y }),
      s('rect', { x: box.x, y: box.y, width: box.w, height: box.h, rx: 4 }),
      s('g.text'));
    el.callouts.set(key, g);
    append(svg, g);
  }
  const lesions = S.M.variants.filter((v) => !v.isRef);
  el.refHint = s('text.t-hint', { x: L.dense.x, y: L.dense.y + L.dense.h + 30 },
    lesions.length ? `Press ${lesions[0].letter}–${lesions[lesions.length - 1].letter} or click a block to remove it.` : '');
  append(svg, el.refHint);
  el.diagram = svg;
  return svg;
}

function setWire(id, on) {
  const p = el.wires[id];
  if (!p) return;
  p.classList.toggle('off', !on);
  p.setAttribute('marker-end', on ? 'url(#ab-arr)' : 'url(#ab-arr-off)');
}

function updateDiagram() {
  if (!el.diagram) return;
  const v = currentVariant();
  const removed = new Set(v.lesion);
  for (const [key, g] of el.blocks) {
    const on = removed.has(key);
    g.classList.toggle('removed', on);
    g.setAttribute('aria-pressed', String(on));
    const rep = g.querySelector('.replacement');
    const at = L.replace[key];
    if (rep && at) {
      const lines = on ? wrap(v.replacementShort ? `→ ${v.replacementShort}` : 'removed', key === 'dense' ? 36 : 19) : [];
      mount(rep, lines.map((line, i) => t(at.x, at.y + i * 13, line, 't-replace', mid)));
    }
  }
  setWire('attGate', !removed.has('gate'));
  setWire('denseGate', !removed.has('dense'));
  setWire('gateHead', !removed.has('gate'));
  setWire('inDense', !removed.has('dense'));
  el.bypass.classList.toggle('on', removed.has('gate'));
  el.diagram.classList.toggle('lesioned', removed.size > 0);
  el.refHint?.classList.toggle('off', !v.isRef);
  el.diagram.querySelectorAll('.ab-zlabel').forEach((g) => g.classList.toggle('off', g.dataset.branch === 'dense' && removed.has('dense')));
  // Simple: one line with the change. Detailed: mean ± sd, seeds below A and p.
  const detail = isDetail();
  for (const [key, g] of el.callouts) {
    const on = key === v.primary;
    g.classList.toggle('on', on);
    if (!on) continue;
    const box = L.callout[key];
    const st = stat(v, S.metric);
    const hgt = detail ? box.h : 24;
    g.querySelector('rect').setAttribute('height', hgt);
    const tie = st.ties ? `, ${st.ties} tied` : '';
    mount(g.querySelector('.text'),
      t(box.x + 10, box.y + 16, null, 'co-1', {}),
      detail && t(box.x + 10, box.y + 31, `${st.below}/${st.n} seeds below A${tie} · ${pText(st.p)}`, 'co-2'));
    const first = g.querySelector('.co-1');
    append(first, detail ? `Δ ${METRIC[S.metric].label}  ` : `${METRIC[S.metric].label}  `,
      s('tspan', { class: 'co-num' }, detail ? `${signed3(st.mean)} ± ${fmt.num(st.sd, 3)}` : signed3(st.mean)),
      detail ? null : s('tspan', { class: 'co-note' }, `  ${chartSub(st)}`));
  }
}

// ------------------------------------------------------------------ ablation chart (F4)
// Built once. A metric change moves the marks (CSS transitions on transform) instead of
// redrawing; a variant change only toggles classes. Simple mode hides the per-seed dots
// until a row is hovered or selected, and hides whiskers, rings and sd.
const CH = { W: 540, labelW: 160, valueW: 62, top: 44, rowH: 58, bottom: 44 };
const LANE = 6.5;

function chartGeometry() {
  const M = S.M;
  const m = S.metric;
  const rows = M.variants.filter((v) => !v.isRef).map((v) => ({ v, st: stat(v, m) }));
  const refSt = stat(M.ref, m);
  let maxAbs = 1e-6;
  for (const { st } of rows) {
    for (const p of st.per) maxAbs = Math.max(maxAbs, Math.abs(p.delta));
    if (st.mean != null) maxAbs = Math.max(maxAbs, Math.abs(st.mean) + (st.sd || 0));
    if (st.seed42 != null) maxAbs = Math.max(maxAbs, Math.abs(st.seed42));
  }
  if (refSt.absSd) maxAbs = Math.max(maxAbs, refSt.absSd);
  const probe = niceTicks(0, maxAbs * 1.06, 3);
  let step = probe.length > 1 ? probe[1] - probe[0] : maxAbs;
  let lim = Math.ceil((maxAbs * 1.06) / step - 1e-9) * step;
  if ((2 * lim) / step > 6) {
    step *= 2;
    lim = Math.ceil((maxAbs * 1.06) / step - 1e-9) * step;
  }
  const ticks = [];
  for (let v = -lim; v <= lim + step * 1e-6; v += step) ticks.push(Number(v.toFixed(10)));
  const x = linear([-lim, lim], [CH.labelW + 8, CH.W - CH.valueW - 6]);
  const dec = Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
  return { rows, refSt, x, ticks, dec };
}

function dodge(per, x, gap = 8) {
  const lanes = [];
  const out = new Map();
  for (const p of [...per].sort((a, b) => a.delta - b.delta)) {
    const px = x(p.delta);
    let li = lanes.findIndex((lx) => px - lx >= gap);
    if (li === -1) li = lanes.length < 3 ? lanes.length : lanes.indexOf(Math.min(...lanes));
    lanes[li] = px;
    out.set(p.seed, li);
  }
  return out;
}

const diamond = (cx, cy, r) => `M${cx},${cy - r} L${cx + r},${cy} L${cx},${cy + r} L${cx - r},${cy} Z`;
const setT = (node, tx, ty, sx = 1) => {
  if (node) node.style.transform = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${sx.toFixed(4)}, 1)`;
};

function barTip(v) {
  const st = stat(v, S.metric);
  const refSt = stat(S.M.ref, S.metric);
  const mm = METRIC[S.metric];
  return h('div',
    h('b', `${v.letter} · ${shortName(v)}`),
    h('div.mono', `${mm.label} ${fmt.signed(st.mean, 4)} vs full model`),
    h('div.small', `${fmt.num(st.absMean, 3)} vs ${fmt.num(refSt.absMean, 3)}, average of ${st.n} runs`),
    h('div.mono.tech', `sd ${fmt.num(st.sd, 4)}${st.t != null ? ` · t = ${st.t.toFixed(2)}, df = ${st.per.length - 1}` : ''} · ${pText(st.p)}`));
}

function seedFocus(seed) {
  if (!ch.svg) return;
  ch.svg.classList.toggle('ab-seedfocus', seed != null);
  ch.svg.querySelectorAll('[data-seed]').forEach((d) => d.classList.toggle('ab-on', seed != null && d.dataset.seed === String(seed)));
}

function buildChart() {
  const M = S.M;
  const lesions = M.variants.filter((v) => !v.isRef);
  if (!lesions.length) return emptyState('flask', 'No lesions to compare', 'ablation.variants holds only the reference model.');
  const { W, labelW, valueW, top, rowH, bottom } = CH;
  const yEnd = top + lesions.length * rowH;
  const H = yEnd + bottom;
  const x0 = labelW + 8;
  const x1 = W - valueW - 6;
  const xc = (x0 + x1) / 2;              // the scale is symmetric, so zero never moves
  const svg = chartSvg(W, H, { label: `Change in each measure when one part of SG-FusionNet is removed; ${M.seeds.length} training runs per variant`, cls: 'ab-chart ab-svg' });
  svg.setAttribute('role', 'group');
  Object.assign(ch, { svg, yEnd, H, xc, rows: new Map() });
  ch.grid = s('g.grid');
  ch.axis = s('g.axis');
  ch.band = s('rect.ab-noise', { x: 0, y: top - 4, width: 1, height: yEnd - top + 4 });
  ch.zeroLabel = s('text.ab-zero-label', { x: xc, y: 12, 'text-anchor': 'middle', tabindex: 0, role: 'button', 'aria-label': 'Select the full model (A)' });
  onActivate(ch.zeroLabel, () => setVariant(M.ref.key));
  ch.axisSimple = s('text.ab-axis-label.simple-only', { x: xc, y: yEnd + 34, 'text-anchor': 'middle' });
  ch.axisTech = s('text.ab-axis-label.tech', { x: xc, y: yEnd + 34, 'text-anchor': 'middle' });
  const rowLayer = s('g');
  append(svg,
    ch.grid, ch.band,
    s('line.ab-zero', { x1: xc, x2: xc, y1: top - 10, y2: yEnd }),
    ch.zeroLabel,
    s('text.ab-hint', { x: xc - 8, y: 29, 'text-anchor': 'end' }, '← worse without it'),
    s('text.ab-hint', { x: xc + 8, y: 29 }, 'better without it →'),
    rowLayer,
    s('line.ab-axisline', { x1: x0, x2: x1, y1: yEnd, y2: yEnd }),
    ch.axis, ch.axisSimple, ch.axisTech);

  lesions.forEach((v, i) => {
    const yTop = top + i * rowH;
    const y0 = yTop + rowH / 2;
    const yb = y0 - 6;
    const g = s('g.ab-crow', { 'data-variant': v.key, tabindex: 0, role: 'button' });
    onActivate(g, () => setVariant(v.key));
    const r = {
      g, yb, yd: y0 + 11,
      bar: s('rect.ab-cbar', { x: 0, y: yb - 7, width: 1, height: 14 }),
      err: s('rect.ab-cerr.tech', { x: 0, y: yb - 0.6, width: 1, height: 1.2 }),
      capL: s('rect.ab-ccap.tech', { x: -0.6, y: yb - 4, width: 1.2, height: 8 }),
      capR: s('rect.ab-ccap.tech', { x: -0.6, y: yb - 4, width: 1.2, height: 8 }),
      mean: s('path.ab-cmean.tech', { d: diamond(0, 0, 4.5) }),
      hit: s('rect.ab-hit', { x: 0, y: yb - 10, width: 1, height: 20 }),
      val: s('text.ab-cval', { x: W - 2, y: yb + 4.5, 'text-anchor': 'end' }),
      sd: s('text.ab-csd.tech', { x: W - 2, y: y0 + 15, 'text-anchor': 'end' }),
      sub: s('text.ab-csub.simple-only', { x: 26, y: y0 + 14 }),
      subT: s('text.ab-csub.tech', { x: 26, y: y0 + 14 }),
      dots: new Map(),
      ring: null,
    };
    for (const seed of M.seeds) {
      const dot = s('circle.ab-cdot', { cx: 0, cy: 0, r: 3.6, 'data-seed': seed });
      dot.addEventListener('pointerenter', (e) => {
        const st = stat(v, S.metric);
        const p = st.per.find((q) => q.seed === seed);
        if (!p) return;
        seedFocus(seed);
        tip.show(e, h('div',
          h('b', `Run with seed ${seed}`),
          h('div.mono', `${METRIC[S.metric].label} ${fmt.signed(p.delta, 4)} vs full model`),
          h('div.small.tech', `${fmt.num(p.value, 4)} vs A ${fmt.num(p.ref, 4)}${num(p.run.best_val_epoch) != null ? `; best validation epoch ${p.run.best_val_epoch} (A: ${p.refRun.best_val_epoch})` : ''}`),
          h('div.small', 'The same seed is lit in every row.')));
      });
      dot.addEventListener('pointermove', (e) => tip.move(e));
      dot.addEventListener('pointerleave', () => {
        seedFocus(null);
        tip.hide();
      });
      r.dots.set(seed, dot);
    }
    if (v.seed42) {
      r.ring = s('circle.ab-cring.tech', { cx: 0, cy: 0, r: 6.8, 'data-seed': SINGLE_SEED });
      bindTip(r.ring, () => {
        const st = stat(v, S.metric);
        return h('div',
          h('b', `Seed-${SINGLE_SEED} run (the single-seed table)`),
          h('div.mono', `Δ ${fmt.signed(st.seed42, 4)} (${fmt.num(st.seed42Abs, 4)} vs A ${fmt.num(S.M.ref.seed42?.[S.metric], 4)})`),
          st.mean != null && Math.sign(st.seed42) !== Math.sign(st.mean) && Math.abs(st.seed42) > EPS && Math.abs(st.mean) > EPS
            ? h('div', `Opposite sign to the ${S.M.seeds.length}-seed mean.`) : null);
      });
    }
    bindTip(r.hit, () => barTip(v));
    append(g,
      s('rect.ab-crow-bg', { x: 0, y: yTop + 1, width: W, height: rowH - 2, rx: 3 }),
      i > 0 ? s('line.ab-crow-rule', { x1: 0, x2: W, y1: yTop, y2: yTop }) : null,
      letterSvg(v, 11, y0 - 6),
      s('text.ab-cname', { x: 26, y: y0 - 2 }, shortName(v)),
      r.sub, r.subT, r.bar, r.err, r.capL, r.capR, r.mean, r.hit, [...r.dots.values()], r.ring, r.val, r.sd);
    append(rowLayer, g);
    ch.rows.set(v.key, r);
  });
  updateChart();
  markChart();
  // Transitions only after the first layout, so the marks do not fly in from the origin.
  setTimeout(() => svg.classList.add('anim'), 60);
  return svg;
}

function updateChart() {
  if (!ch.svg) return;
  const { rows, refSt, x, ticks, dec } = chartGeometry();
  const mm = METRIC[S.metric];
  const { top } = CH;
  const tickFmt = (v) => (Math.abs(v) < 1e-12 ? '0' : fmt.signed(v, dec));
  mount(ch.grid, ticks.map((v) => s('line', { x1: x(v), x2: x(v), y1: top - 4, y2: ch.yEnd })));
  mount(ch.axis, ticks.map((v) => [
    s('line', { x1: x(v), x2: x(v), y1: ch.yEnd, y2: ch.yEnd + 4 }),
    s('text', { x: x(v), y: ch.yEnd + 16, 'text-anchor': 'middle' }, tickFmt(v))]));
  const sdA = refSt.absSd || 0;
  setT(ch.band, x(-sdA), 0, Math.max(0.5, x(sdA) - x(-sdA)));
  ch.band.classList.toggle('off', !S.noise || !sdA);
  ch.zeroLabel.textContent = `full model (A) ${fmt.num(refSt.absMean, 3)}`;
  ch.axisSimple.textContent = `change in ${mm.label} against the full model`;
  ch.axisTech.textContent = `Δ ${mm.label} = variant − full model, same seed`;
  for (const { v, st } of rows) {
    const r = ch.rows.get(v.key);
    if (!r) continue;
    r.g.setAttribute('aria-label', `Variant ${v.letter}, ${shortName(v)}: ${mm.label} ${signed3(st.mean)} against the full model, ${chartSub(st)}. Select.`);
    r.g.classList.toggle('empty', st.mean == null);
    if (st.mean == null) continue;
    const xz = x(0);
    const xm = x(st.mean);
    setT(r.bar, Math.min(xz, xm), 0, Math.max(1, Math.abs(xm - xz)));
    setT(r.mean, xm, r.yb);
    const sd = st.sd || 0;
    const xa = x(st.mean - sd);
    const xb = x(st.mean + sd);
    setT(r.err, xa, 0, Math.max(0.5, xb - xa));
    setT(r.capL, xa, 0);
    setT(r.capR, xb, 0);
    r.hit.setAttribute('x', Math.min(xz, xm, xa) - 6);
    r.hit.setAttribute('width', Math.max(xz, xm, xb) - Math.min(xz, xm, xa) + 12);
    const lanes = dodge(st.per, x);
    for (const [seed, dot] of r.dots) {
      const p = st.per.find((q) => q.seed === seed);
      dot.classList.toggle('gone', !p);
      if (p) setT(dot, x(p.delta), r.yd + (lanes.get(seed) || 0) * LANE);
    }
    if (r.ring) {
      const show = st.seed42 != null;
      r.ring.classList.toggle('gone', !show);
      if (show) setT(r.ring, x(st.seed42), r.yd + (lanes.get(SINGLE_SEED) || 0) * LANE);
    }
    r.val.textContent = signed3(st.mean);
    r.sd.textContent = `± ${fmt.num(st.sd, 3)}`;
    r.sub.textContent = chartSub(st);
    r.subT.textContent = `${st.below}/${st.n} seeds below A${st.ties ? `, ${st.ties} tied` : ''}`;
  }
}

function markChart() {
  for (const [key, r] of ch.rows) r.g.classList.toggle('sel', key === S.variant);
  ch.zeroLabel?.classList.toggle('sel', S.variant === S.M.ref.key);
}

function chartLegend() {
  const glyph = (kind) => {
    const svg = s('svg', { viewBox: '0 0 22 14', width: 22, height: 14, 'aria-hidden': 'true', class: 'ab-glyph' });
    if (kind === 'mean') append(svg, s('rect', { x: 2, y: 4, width: 11, height: 6, class: 'bar' }), s('path', { d: 'M2,7 H20 M2,4 V10 M20,4 V10', class: 'err' }), s('path', { d: diamond(13, 7, 4), class: 'mean' }));
    if (kind === 'dot') append(svg, s('circle', { cx: 11, cy: 7, r: 3.6, class: 'dot' }));
    if (kind === 'ring') append(svg, s('circle', { cx: 11, cy: 7, r: 3.2, class: 'dot' }), s('circle', { cx: 11, cy: 7, r: 6, class: 'ring' }));
    if (kind === 'band') append(svg, s('rect', { x: 3, y: 1, width: 16, height: 12, class: 'band' }), s('line', { x1: 11, x2: 11, y1: 0, y2: 14, class: 'zero' }));
    return svg;
  };
  const n = S.M.seeds.length;
  return [
    h('div.ab-clegend.simple-only',
      h('span', glyph('band'), 'Shaded: how much the full model itself varies between runs'),
      h('span', glyph('dot'), 'Hover a row to see its runs')),
    h('div.ab-clegend.tech',
      h('span', glyph('mean'), `${n}-seed mean ± 1 sd`),
      h('span', glyph('dot'), 'one seed'),
      h('span', glyph('ring'), `seed-${SINGLE_SEED} run`),
      h('span', glyph('band'), 'A’s own seed sd'),
      h('span.spacer'),
      switchCtl('Show A’s seed noise', S.noise, (on) => {
        S.noise = on;
        ch.band?.classList.toggle('off', !on);
      }, { title: 'Shade ±1 sd of the full model across its own seeds' })),
  ];
}

// ------------------------------------------------------------------ variant list (accordion)
// One row per variant: letter, short name, the plain lesion and the change on the plotted
// metric. The selected row opens to say what happened; Detailed adds the statistics.
function profileScale() {
  let mx = 1e-6;
  for (const v of S.M.variants) {
    if (v.isRef) continue;
    for (const m of METRICS) {
      const st = stat(v, m.key);
      if (st.mean != null) mx = Math.max(mx, Math.abs(st.mean) + (st.sd || 0));
    }
  }
  return mx;
}

function miniDelta(st, scale) {
  const W = 112;
  const H = 14;
  const c = W / 2;
  const k = (W / 2 - 3) / scale;
  const X = (d) => c + clamp(d, -scale, scale) * k;
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'ab-mini', 'aria-hidden': 'true' });
  if (st.mean == null) return svg;
  append(svg,
    s('line', { x1: c, x2: c, y1: 0, y2: H, class: 'zero' }),
    s('rect', { x: Math.min(c, X(st.mean)), y: 3.5, width: Math.max(1, Math.abs(X(st.mean) - c)), height: 7, class: 'bar' }),
    st.sd ? s('line', { x1: X(st.mean - st.sd), x2: X(st.mean + st.sd), y1: 7, y2: 7, class: 'err' }) : null,
    s('rect', { x: X(st.mean) - 1.2, y: 2, width: 2.4, height: 10, class: 'mean' }));
  return svg;
}

function profileList(v) {
  const m = S.metric;
  if (v.isRef) {
    return [
      h('div.ab-prof-head', h('span.micro', 'Every test metric'), h('span.small.muted', 'mean ± sd · range · click to plot')),
      h('div.ab-prof', METRICS.map((x) => {
        const s2 = stat(v, x.key);
        return h('button.ab-prof-row.ref', { type: 'button', 'aria-pressed': String(x.key === m), onclick: () => setMetric(x.key), title: `Plot ${x.label}` },
          h('span.ab-prof-label', x.label),
          h('span.ab-prof-val', fmt.num(s2.absMean, 3), h('small', ` ± ${fmt.num(s2.absSd, 3)}`)),
          h('span.ab-prof-range', s2.min != null ? `${fmt.num(s2.min, 3)}–${fmt.num(s2.max, 3)}` : ''));
      })),
    ];
  }
  const scale = profileScale();
  return [
    h('div.ab-prof-head', h('span.micro', 'Δ on every test metric'), h('span.small.muted', 'mean ± sd · seeds below A')),
    h('div.ab-prof', METRICS.map((x) => {
      const s2 = stat(v, x.key);
      const row = h('button.ab-prof-row', { type: 'button', 'aria-pressed': String(x.key === m), onclick: () => setMetric(x.key) },
        h('span.ab-prof-label', x.label),
        h('span.ab-prof-val', signed3(s2.mean)),
        miniDelta(s2, scale),
        h('span.ab-prof-below', `${s2.below}/${s2.n}`));
      bindTip(row, () => h('div', h('b', `${x.label}: (${v.letter}) − (A)`),
        h('div.mono', `mean ${fmt.signed(s2.mean, 4)}  sd ${fmt.num(s2.sd, 4)}`),
        h('div', `${s2.below} of ${s2.n} seeds below A${s2.ties ? `, ${s2.ties} tied` : ''} · ${pText(s2.p)}`),
        h('div.small', 'Bar: mean; whisker: ±1 sd; same scale on every row. Click to plot.')));
      return row;
    })),
  ];
}

function refDetail(v, st) {
  const mm = METRIC[S.metric];
  const deployed = refIsDeployed();
  const sorted = st.per.map((p) => p.value).sort((x, y) => x - y);
  const rank = st.seed42Abs != null ? sorted.findIndex((x) => Math.abs(x - st.seed42Abs) < 1e-9) + 1 : 0;
  const nBlocks = Object.values(S.arch.params).filter((p) => p != null).length;
  return h('div.ab-vd',
    h('div.ab-vd-line', h('span', `${mm.label}, average of ${st.n} training runs: `, h('b.mono', fmt.num(st.absMean, 3)), h('span.mono.muted', ` ± ${fmt.num(st.absSd, 3)}`))),
    st.min != null && h('div.ab-vd-abs', `The runs ranged from ${fmt.num(st.min, 3)} to ${fmt.num(st.max, 3)}.`),
    h('div.ab-vd-tech.tech',
      profileList(v),
      h('p.ab-ro-foot',
        `${fmt.int(v.params)} parameters${S.arch.sum === v.params ? ` (the sum of the ${nBlocks} blocks in the diagram)` : ''}. `,
        st.seed42Abs != null && rank ? `Seed ${SINGLE_SEED}${deployed ? ', the checkpoint this server deploys,' : ''} scores ${fmt.num(st.seed42Abs, 3)} on ${mm.word}: the ${ordinalWord(rank, sorted.length)} of A's ${sorted.length} runs.` : '')));
}

function lesionDetail(v, st) {
  const ref = S.M.ref;
  const refSt = stat(ref, S.metric);
  const mm = METRIC[S.metric];
  return h('div.ab-vd',
    h('div.ab-vd-line', seedDots(st, 4.5), h('span', plainVerdict(st))),
    h('div.ab-vd-abs', `${mm.label} ${fmt.num(st.absMean, 3)} vs ${fmt.num(refSt.absMean, 3)} for the full model (averages).`),
    sideEffect(v),
    h('div.ab-vd-tech.tech',
      h('div.ab-vd-kv',
        h('span', h('span.micro', 'Paired Δ'), h('b.mono', `${fmt.signed(st.mean, 4)} ± ${fmt.num(st.sd, 4)}`)),
        h('span', h('span.micro', 'Paired t-test'), h('span.mono', st.t != null ? `t = ${st.t.toFixed(2)}, df = ${st.per.length - 1}, ${pText(st.p)}` : pText(st.p)))),
      h('div.ab-vd-verdict', abTag(verdict(st))),
      profileList(v),
      h('p.ab-ro-foot',
        `${v.label}${v.kind ? ` (${kindLabel(v)})` : ''}: ${describe(v)} `,
        `${fmt.int(v.params)} parameters (${signedInt(v.params - ref.params)} vs A).`,
        st.seed42 != null ? ` Seed-${SINGLE_SEED} run alone: Δ ${signed3(st.seed42)}.` : '')));
}

function buildList() {
  const list = h('div.ab-vlist', { role: 'list', 'aria-label': 'Ablation variants' });
  el.vrows.clear();
  for (const v of S.M.variants) {
    const val = h('span.ab-vrow-val');
    const head = h('button.ab-vrow-head', { type: 'button', 'aria-expanded': 'false', title: `${v.label}. Key ${v.letter}.`, onclick: () => setVariant(v.key) },
      letterBadge(v),
      h('span.ab-vrow-main', h('span.ab-vrow-name', shortName(v)), h('span.ab-vrow-what', plainWhat(v))),
      val);
    const inner = h('div.ab-vrow-inner');
    const item = h(`div.ab-vrow${v.isRef ? '.ref' : ''}`, { role: 'listitem', 'data-variant': v.key }, head, h('div.ab-vrow-body', inner));
    el.vrows.set(v.key, { item, head, val, inner });
    append(list, item);
  }
  return list;
}

function renderList() {
  if (!el.vrows.size) return;
  for (const v of S.M.variants) {
    const r = el.vrows.get(v.key);
    const st = stat(v, S.metric);
    mount(r.val, v.isRef ? fmt.num(st.absMean, 3) : signed3(st.mean));
    r.val.title = v.isRef ? `${METRIC[S.metric].label}, average of ${st.n} runs` : `Change in ${METRIC[S.metric].label} against the full model`;
    mount(r.inner, guard(`Variant ${v.letter}`, () => (v.isRef ? refDetail(v, st) : lesionDetail(v, st))));
  }
  markList();
}

function markList() {
  for (const [key, r] of el.vrows) {
    const on = key === S.variant;
    r.item.classList.toggle('open', on);
    r.head.setAttribute('aria-expanded', String(on));
  }
}

// ------------------------------------------------------------------ takeaways (computed, Detailed)
// Every sentence is generated from the paired statistics with fixed rules: p < 0.05 is
// "significant"; at least n - 1 of n seeds in one direction is "consistent"; anything else
// is "within seed noise". No sentence is written by hand for a particular variant.
function changePhrase(v) {
  const noun = BLOCKS[v.primary]?.noun || v.name.replace(/^w\/o\s+/i, '');
  return v.replacement ? `Replacing ${noun} with ${v.replacement}` : `Removing ${noun}`;
}

function splitPhrase(st) {
  return `${st.below} below, ${st.above ?? 0} above${st.ties ? `, ${st.ties} tied` : ''}`;
}

function verdictSentence(st, isLead, nLesions) {
  const word = METRIC[st.m].word;
  const sig = isSig(st);
  const drop = st.mean < -EPS;
  const gain = st.mean > EPS;
  const consDrop = drop && st.below >= st.n - 1;
  const consGain = gain && (st.above ?? 0) >= st.n - 1;
  if (drop && isLead) {
    const lead = `The largest drop in ${word} of the ${nLesions} lesions.`;
    if (sig) return `${lead} It is significant in a paired t-test over ${st.n} seeds.`;
    if (consDrop) return `${lead} ${st.below} of ${st.n} seeds agree in direction, but with ${st.n} seeds the paired t-test is not significant.`;
    return `${lead} The seeds disagree on the sign (${splitPhrase(st)}), so even this is within seed noise.`;
  }
  if (drop) {
    if (sig) return `A significant drop in ${word}.`;
    if (consDrop && Math.abs(st.mean) >= st.sd) return `A small but consistent drop (${st.below} of ${st.n} seeds below); not significant.`;
    if (consDrop) return `${st.below} of ${st.n} seeds are below the full model, but the spread across seeds (sd ${fmt.num(st.sd, 3)}) is larger than the drop; not significant.`;
    return `Within seed noise (${splitPhrase(st)}).`;
  }
  if (gain) {
    if (sig) return `Significantly higher than the full model on ${word}.`;
    if (consGain) return `Higher on ${st.above} of ${st.n} seeds, but not significant.`;
    return `Slightly higher on average, within seed noise (${splitPhrase(st)}).`;
  }
  return `No change on average (${splitPhrase(st)}).`;
}

function validationSentence(v) {
  const val = stat(v, VAL_METRIC.key);
  if (val.mean == null || val.n < 2) return '';
  if (val.mean > EPS) return ` On the validation split the mean change is ${signed3(val.mean)} (${val.below} of ${val.n} seeds lower), so validation does not confirm the drop.`;
  if (val.mean < -EPS) return ` Validation Macro-F1 moves the same way (${signed3(val.mean)}, ${val.below} of ${val.n} seeds lower).`;
  return ' Validation Macro-F1 does not move on average.';
}

function sideEffects(v, m) {
  const others = METRICS.filter((x) => x.key !== m).map((x) => stat(v, x.key)).filter((o) => o.mean != null && o.n >= 2);
  const drops = others.filter((o) => o.mean < -EPS && o.below >= o.n - 1).sort((a, b) => a.mean - b.mean);
  const gains = others.filter((o) => o.mean > EPS && (o.above ?? 0) >= o.n - 1).sort((a, b) => b.mean - a.mean);
  const parts = [];
  if (drops[0]) parts.push(`${capitalise(METRIC[drops[0].m].word)} falls on ${drops[0].below} of ${drops[0].n} seeds (${signed3(drops[0].mean)})`);
  if (gains[0]) parts.push(`${parts.length ? METRIC[gains[0].m].word : capitalise(METRIC[gains[0].m].word)} rises on ${gains[0].above} of ${gains[0].n} seeds (${signed3(gains[0].mean)})`);
  return parts.length ? ` ${parts.join('; ')}.` : '';
}

function buildTakeaways() {
  const M = S.M;
  const m = S.metric;
  const word = METRIC[m].word;
  const rows = M.variants.filter((v) => !v.isRef).map((v) => ({ v, st: stat(v, m) })).filter((r) => r.st.mean != null);
  if (!rows.length) return { items: [], note: null };
  const lead = [...rows].sort((a, b) => a.st.mean - b.st.mean)[0];
  const items = [lead, ...rows.filter((r) => r !== lead)].map(({ v, st }) => {
    const isLead = v === lead.v;
    let text = verdictSentence(st, isLead, rows.length);
    if (isLead && st.mean < -EPS && m === 'macro_f1') text += validationSentence(v);
    text += sideEffects(v, m);
    if (v.params != null && M.ref.params && v.params < 0.8 * M.ref.params) {
      text += ` It keeps ${pct0(v.params / M.ref.params)} of the full model's parameters (${fmt.int(v.params)}).`;
    }
    return { v, st, text };
  });
  // What the single-seed table alone would have said.
  const up = rows.filter((r) => r.st.seed42 != null && r.st.seed42 > EPS).length;
  const refSt = stat(M.ref, m);
  const sorted = refSt.per.map((p) => p.value).sort((a, b) => a - b);
  const rank = refSt.seed42Abs != null ? sorted.findIndex((x) => Math.abs(x - refSt.seed42Abs) < 1e-9) + 1 : 0;
  const n = M.seeds.length;
  let note = null;
  if (rows.some((r) => r.st.seed42 != null)) {
    const why = rank ? ` A's seed-${SINGLE_SEED} run is the ${ordinalWord(rank, sorted.length)} of its ${sorted.length} (${fmt.num(refSt.seed42Abs, 3)} against a ${n}-seed mean of ${fmt.num(refSt.absMean, 3)}).` : '';
    const ups5 = rows.filter((r) => r.st.mean > EPS).length;
    const downs5 = rows.filter((r) => r.st.mean < -EPS).length;
    const sigDown = rows.filter((r) => r.st.mean < -EPS && isSig(r.st)).length;
    const sig5 = rows.filter((r) => r.st.mean > EPS && isSig(r.st)).length;
    if (up === rows.length && downs5 === 0) {
      const flat = rows.length - ups5;
      note = `At seed ${SINGLE_SEED} alone, all ${rows.length} variants score above the full model on test ${word}.${why} Over ${n} seeds no mean is below zero either (${ups5} above${flat ? `, ${flat} about zero` : ''}), ${sig5 ? `and ${sig5} of the gains ${sig5 === 1 ? 'is' : 'are'} significant.` : 'but none of the gains is significant.'}`;
    } else if (up === rows.length) {
      note = `At seed ${SINGLE_SEED} alone, all ${rows.length} variants score above the full model on test ${word}.${why} A single-seed ablation would have suggested that no component helps; over ${n} seeds, ${downs5} of the ${rows.length} means are below zero (${sigDown ? `${sigDown} significantly` : 'none significantly'}), which is why the chart shows every seed.`;
    } else if (up > 0) {
      note = `At seed ${SINGLE_SEED} alone, ${up} of ${rows.length} variants score above the full model on test ${word}; over ${n} seeds, ${ups5} of the ${rows.length} means are above zero.${why}`;
    } else {
      note = downs5 === rows.length
        ? `At seed ${SINGLE_SEED} alone, no variant scores above the full model on test ${word}. Here the single seed agrees with the ${n}-seed means, which are all below zero.`
        : `At seed ${SINGLE_SEED} alone, no variant scores above the full model on test ${word}, but only ${downs5} of the ${rows.length} ${n}-seed means are below zero.`;
    }
  }
  return { items, note };
}

function significanceTech() {
  const g = significance();
  if (!g.tests) return null;
  const count = g.sig === 0 ? 'None' : String(g.sig);
  const verb = g.sig === 1 ? 'is' : 'are';
  return h('p.ab-signote',
    h('b', 'Significance. '),
    `${count} of the ${g.tests} paired differences (${g.lesions} lesions × ${METRICS.length} test metrics) ${g.sig === 0 ? 'is' : verb} significant at p < 0.05 in a two-sided paired t-test with ${g.n} seeds (df = ${g.n - 1}, no correction for multiple comparisons).`,
    g.best ? ` The smallest p is ${fmtP(g.best.p)} (${g.best.v.letter}, ${g.best.m.label}).` : '');
}

function renderTakeaways() {
  if (!el.takeaways) return;
  const { items, note } = buildTakeaways();
  mount(el.takeaways,
    h('div.ab-tk-title.micro', `What the chart shows · ${METRIC[S.metric].label}`),
    items.length ? h('ol.ab-tk', items.map(({ v, st, text }) => h('li', { 'data-variant': v.key, class: v.key === S.variant ? 'sel' : null },
      h('button.ab-tk-head', { type: 'button', onclick: () => setVariant(v.key), title: `Select variant ${v.letter}` },
        letterBadge(v),
        h('b.mono', signed3(st.mean)),
        h('span.mono.muted', `± ${fmt.num(st.sd, 3)}`),
        h('span.ab-tk-meta', `${st.below}/${st.n} below · ${pText(st.p)}`)),
      h('p', h('b', `${changePhrase(v)}.`), ' ', text)))) : emptyState('info', 'Nothing to summarise', 'No lesion has paired runs for this metric.'));
  if (el.seedNote) {
    mount(el.seedNote, significanceTech(), note ? h('p', h('b', `Seed ${SINGLE_SEED} alone. `), note) : null);
  }
}

function markTakeaways() {
  el.takeaways?.querySelectorAll('li[data-variant]').forEach((li) => li.classList.toggle('sel', li.dataset.variant === S.variant));
}

// The plain-language honesty line under the chart (Simple).
function honestNote() {
  const g = significance();
  if (!g.tests) return null;
  return h('p.ab-honest', icon('info', 16), h('span',
    `Each variant was trained ${g.n} times. `,
    g.sig === 0
      ? 'None of these differences is statistically significant, so read them as hints, not proof.'
      : `Only ${g.sig} of the ${g.tests} differences across all measures ${g.sig === 1 ? 'is' : 'are'} statistically significant; read the rest as hints, not proof.`));
}

// ------------------------------------------------------------------ Table 1 all variants (Detailed)
function deltaCell(st, d = 3) {
  if (st.isRef) return h('span.muted', '—');
  return h(`span${consistent(st) ? '.ab-strong' : ''}`, { title: `${fmt.signed(st.mean, 4)} ± ${fmt.num(st.sd, 4)} · ${st.below}/${st.n} seeds below A · ${pText(st.p)}` }, fmt.signed(st.mean, d));
}

function renderTable() {
  if (!el.table) return;
  const M = S.M;
  const seedMode = S.tableMode === 'seed42';
  const delta = S.tableDelta;
  const ref42 = M.ref.seed42 || {};
  const allMetrics = [...METRICS, VAL_METRIC];
  const rows = M.variants.map((v) => {
    const r = { key: v.key, v, isRef: v.isRef, letter: v.letter, params: v.params };
    for (const mt of allMetrics) {
      const st = stat(v, mt.key);
      r[`st_${mt.key}`] = st;
      if (seedMode) {
        const abs = num(v.seed42?.[mt.key]);
        r[mt.key] = delta ? (v.isRef ? 0 : num(v.seed42?.[`delta_${mt.key}`]) ?? (abs != null && num(ref42[mt.key]) != null ? abs - ref42[mt.key] : null)) : abs;
      } else {
        r[mt.key] = delta ? st.mean : st.absMean;
      }
    }
    r.d_macro_f1 = seedMode ? num(v.seed42?.delta_macro_f1) ?? (v.isRef ? 0 : null) : r.st_macro_f1.mean;
    r.abs_macro_f1 = seedMode ? num(v.seed42?.macro_f1) : r.st_macro_f1.absMean;
    r.below = v.isRef ? -1 : r.st_macro_f1.below;
    r.epoch = num(v.seed42?.best_val_epoch);
    return r;
  });
  const variantCol = {
    key: 'letter', label: 'Variant', sortValue: (r) => r.letter,
    render: (r) => h('div.ab-vcell', letterBadge(r.v), h('div', h('div.ab-vname', r.v.name), h('div.ab-vwhat', describe(r.v, { short: true })))),
  };
  const paramsCol = {
    key: 'params', label: 'Params', align: 'r',
    render: (r) => h('div.ab-num2', fmt.int(r.params), !r.isRef && h('small', signedInt(r.params - M.ref.params))),
  };
  const metricCol = (mt, label = mt.label) => ({
    key: mt.key, label: keepHyphens(delta ? `Δ ${label}` : label), align: 'r', title: delta ? `${mt.label}, variant − full model` : mt.label,
    render: (r) => {
      const v = r[mt.key];
      if (v == null) return h('span.muted', '—');
      if (!delta) return h('span.mono', fmt.num(v, 3));
      if (r.isRef) return h('span.muted', '—');
      if (seedMode) return h('span.mono', fmt.signed(v, 3));
      return deltaCell(r[`st_${mt.key}`]);
    },
  });
  let columns;
  if (seedMode) {
    columns = [
      variantCol, paramsCol,
      { key: 'epoch', label: 'Best epoch', align: 'r', title: 'Epoch with the best validation Macro-F1 (the checkpoint kept)', render: (r) => h('span.mono', r.epoch ?? '—') },
      metricCol(VAL_METRIC, 'Val M-F1'),
      { key: 'abs_macro_f1', label: keepHyphens('Macro-F1'), align: 'r', render: (r) => h('span.mono', fmt.num(r.abs_macro_f1, 3)) },
      { key: 'd_macro_f1', label: keepHyphens('Δ Macro-F1'), align: 'r', render: (r) => (r.isRef ? h('span.muted', '—') : h('span.mono', signed3(r.d_macro_f1))) },
      ...METRICS.filter((mt) => mt.key !== 'macro_f1').map((mt) => metricCol(mt, shortHead(mt))),
    ];
  } else {
    columns = [
      variantCol, paramsCol,
      { key: 'abs_macro_f1', label: keepHyphens('Macro-F1'), align: 'r', title: `Mean ± sd over ${M.seeds.length} seeds`, render: (r) => h('div.ab-num2', fmt.num(r.abs_macro_f1, 3), h('small', `± ${fmt.num(r.st_macro_f1.absSd, 3)}`)) },
      { key: 'd_macro_f1', label: keepHyphens('Δ Macro-F1'), align: 'r', title: 'Paired change vs the full model: mean ± sd', render: (r) => (r.isRef ? h('span.muted', '—') : h('div.ab-num2', deltaCell(r.st_macro_f1), h('small', `± ${fmt.num(r.st_macro_f1.sd, 3)}`))) },
      { key: 'below', label: 'Below A', align: 'c', title: 'Seeds where the variant’s Macro-F1 is below the full model', render: (r) => (r.isRef ? h('span.muted', '—') : h('span.ab-below', seedDots(r.st_macro_f1, 3.6), h('span.mono', `${r.st_macro_f1.below}/${r.st_macro_f1.n}`))) },
      ...METRICS.filter((mt) => mt.key !== 'macro_f1').map((mt) => metricCol(mt, shortHead(mt))),
      metricCol(VAL_METRIC, 'Val M-F1'),
    ];
  }
  const table = sortableTable({
    columns, rows, compact: true,
    rowClass: (r) => [r.isRef ? 'ours' : null, `v-${r.key}`, r.key === S.variant ? 'ab-sel' : null].filter(Boolean).join(' '),
    onRowClick: (r) => setVariant(r.key),
  });
  mount(el.table, table);
}

function shortHead(mt) {
  return { accuracy: 'Accuracy', roc_auc_ovr: 'ROC-AUC', pr_auc_ap: 'PR-AUC', enrolled_recall: 'Enr. recall', dropout_recall: 'Drop. recall', enrolled_f1: 'Enr. F1' }[mt.key] || mt.label;
}

function markTable() {
  el.table?.querySelectorAll('tbody tr').forEach((tr) => tr.classList.toggle('ab-sel', tr.classList.contains(`v-${S.variant}`)));
}

function downloadRuns() {
  const runs = S.b?.ablation?.runs || [];
  if (!runs.length) return;
  const cols = Object.keys(runs[0]);
  download('eduguard_ablation_runs.csv', toCsv(runs, cols), 'text/csv');
}

// ------------------------------------------------------------------ validation-only tuning (Detailed)
function tuneLevels(rows, key) {
  return [...new Set(rows.map((r) => r[key]))].filter((x) => x != null).sort((a, b) => a - b);
}

function tuningGrid(rows) {
  const R1 = tuneLevels(rows, 'token_dim');
  const R2 = tuneLevels(rows, 'dropout');
  const C1 = tuneLevels(rows, 'focal_gamma');
  const C2 = tuneLevels(rows, 'class_balance_beta');
  const rowKeys = R1.flatMap((a) => R2.map((b) => [a, b]));
  const colKeys = C1.flatMap((a) => C2.map((b) => [a, b]));
  const find = (r, c) => rows.find((x) => x.token_dim === r[0] && x.dropout === r[1] && x.focal_gamma === c[0] && x.class_balance_beta === c[1]);
  const W = 440;
  const labelW = 112;
  const top = 52;
  const cellH = 42;
  const cellW = (W - labelW - 4) / Math.max(1, colKeys.length);
  const H = top + rowKeys.length * cellH + 8;
  const means = rows.map((r) => r.val_macro_f1_mean).filter((v) => num(v) != null);
  const lo = Math.min(...means);
  const hi = Math.max(...means);
  const svg = chartSvg(W, H, { label: 'Mean validation Macro-F1 of every tuning configuration', cls: 'ab-tune ab-svg' });
  C1.forEach((g, gi) => {
    const x0 = labelW + gi * C2.length * cellW;
    const span = C2.length * cellW;
    append(svg, s('text.ab-th1', { x: x0 + span / 2, y: 14, 'text-anchor': 'middle' }, `focal γ = ${lvl(g)}`),
      s('line.ab-thrule', { x1: x0 + 6, x2: x0 + span - 6, y1: 21, y2: 21 }));
  });
  colKeys.forEach((c, j) => append(svg, s('text.ab-th2', { x: labelW + j * cellW + cellW / 2, y: 40, 'text-anchor': 'middle' }, `β = ${c[1]}`)));
  R1.forEach((d, di) => {
    const y0 = top + di * R2.length * cellH;
    const span = R2.length * cellH;
    const params = rows.find((r) => r.token_dim === d)?.params;
    append(svg,
      s('text.ab-th1', { x: 6, y: y0 + span / 2 - 3 }, `d = ${d}`),
      params != null && s('text.ab-th3', { x: 6, y: y0 + span / 2 + 12 }, fmt.int(params)),
      s('line.ab-thrule', { x1: 72, x2: 72, y1: y0 + 6, y2: y0 + span - 6 }));
  });
  rowKeys.forEach((r, i) => append(svg, s('text.ab-th2', { x: labelW - 8, y: top + i * cellH + cellH / 2 + 4, 'text-anchor': 'end' }, `p = ${r[1]}`)));
  el.tuneCells = [];
  rowKeys.forEach((r, i) => colKeys.forEach((c, j) => {
    const row = find(r, c);
    const x0 = labelW + j * cellW;
    const y0 = top + i * cellH;
    const g = s('g.ab-tcell');
    if (!row) {
      append(g, s('rect', { x: x0 + 2, y: y0 + 2, width: cellW - 4, height: cellH - 4, rx: 2, class: 'empty' }), s('text.ab-tval', { x: x0 + cellW / 2, y: y0 + cellH / 2 + 4, 'text-anchor': 'middle' }, '—'));
      append(svg, g);
      return;
    }
    // Light sequential scale: dark ink stays readable on every cell.
    const tv = hi > lo ? (row.val_macro_f1_mean - lo) / (hi - lo) : 0.5;
    const fill = mix(HEX.card, HEX.accent, 0.05 + 0.42 * tv);
    append(g,
      s('rect', { x: x0 + 2, y: y0 + 2, width: cellW - 4, height: cellH - 4, rx: 2, fill, class: row.selected ? 'sel' : null }),
      s('text.ab-tval', { x: x0 + cellW / 2, y: y0 + cellH / 2 + 1, 'text-anchor': 'middle' }, fmt.num(row.val_macro_f1_mean, 3)),
      s('text.ab-tsd', { x: x0 + cellW / 2, y: y0 + cellH / 2 + 14, 'text-anchor': 'middle' }, `±${fmt.num(row.val_macro_f1_std, 3)}`),
      row.selected ? s('path.ab-tmark', { d: `M${x0 + cellW - 2},${y0 + 2} v12 l-12,-12 z` }) : null);
    for (const hp of TUNE_HP) g.dataset[hp.key] = String(row[hp.key]);
    bindTip(g, () => h('div',
      h('b', TUNE_HP.map((hp) => `${hp.sym} = ${lvl(row[hp.key])}`).join(' · ')),
      h('div.mono', `val Macro-F1 ${fmt.num(row.val_macro_f1_mean, 4)} ± ${fmt.num(row.val_macro_f1_std, 4)}`),
      h('div.mono', `min ${fmt.num(row.val_macro_f1_min, 4)} · max ${fmt.num(row.val_macro_f1_max, 4)}`),
      h('div', `${fmt.int(row.params)} parameters`),
      row.selected && h('div', h('b', 'Selected configuration.'))));
    el.tuneCells.push(g);
    append(svg, g);
  }));
  return svg;
}

const configName = (r) => TUNE_HP.map((hp) => `${hp.sym}${lvl(r[hp.key])}`).join(' ');

// Every configuration ranked by mean validation Macro-F1 with its seed sd, against a band of
// +-1 sd around the selected configuration: shows how sharp the top of the ranking is.
function tuningRanks(rows) {
  const ranked = rows.filter((r) => num(r.val_macro_f1_mean) != null).sort((a, b) => b.val_macro_f1_mean - a.val_macro_f1_mean);
  if (ranked.length < 2) return null;
  const sel = ranked.find((r) => r.selected);
  const W = 440;
  const labelW = 138;
  const rowH = 14;
  const top = 26;
  const yEnd = top + ranked.length * rowH;
  const H = yEnd + 36;
  const sd = (r) => num(r.val_macro_f1_std) || 0;
  const lo0 = Math.min(...ranked.map((r) => r.val_macro_f1_mean - sd(r)));
  const hi0 = Math.max(...ranked.map((r) => r.val_macro_f1_mean + sd(r)));
  const ticks = niceTicks(lo0, hi0, 4);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 0.01;
  const lo = Math.min(lo0, ticks[0] ?? lo0);
  const hi = Math.max(hi0, ticks[ticks.length - 1] ?? hi0);
  const x = linear([lo - step * 0.15, hi + step * 0.15], [labelW + 8, W - 8]);
  const svg = chartSvg(W, H, { label: 'Tuning configurations ranked by mean validation Macro-F1, with seed sd', cls: 'ab-rank ab-svg' });
  if (sel) {
    append(svg,
      s('rect.ab-rk-band', { x: x(sel.val_macro_f1_mean - sd(sel)), y: top - 4, width: x(sel.val_macro_f1_mean + sd(sel)) - x(sel.val_macro_f1_mean - sd(sel)), height: yEnd - top + 4 }),
      s('text.ab-rk-note', { x: x(sel.val_macro_f1_mean), y: top - 10, 'text-anchor': 'middle' }, 'selected ± 1 sd'));
  }
  append(svg,
    s('g.grid', ticks.map((v) => s('line', { x1: x(v), x2: x(v), y1: top - 4, y2: yEnd }))),
    s('g.axis',
      s('line', { x1: x(lo - step * 0.15), x2: x(hi + step * 0.15), y1: yEnd, y2: yEnd }),
      ticks.map((v) => [s('line', { x1: x(v), x2: x(v), y1: yEnd, y2: yEnd + 4 }), s('text', { x: x(v), y: yEnd + 16, 'text-anchor': 'middle' }, fmt.num(v, 2))])),
    s('text.ab-rk-axis', { x: (labelW + W) / 2, y: yEnd + 31, 'text-anchor': 'middle' }, 'mean validation Macro-F1 ± 1 sd over tuning seeds'));
  ranked.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    const isSel = r === sel;
    const g = s('g.ab-rk-row', { class: isSel ? 'sel' : null },
      s('rect.ab-hit', { x: 0, y: y - rowH / 2, width: W, height: rowH }),
      s('text.ab-rk-label', { x: labelW - 4, y: y + 4, 'text-anchor': 'end' }, `${i + 1}. ${configName(r)}`),
      s('line.ab-rk-err', { x1: x(r.val_macro_f1_mean - sd(r)), x2: x(r.val_macro_f1_mean + sd(r)), y1: y, y2: y }),
      s('circle.ab-rk-dot', { cx: x(r.val_macro_f1_mean), cy: y, r: isSel ? 4 : 3.2 }));
    g.addEventListener('pointerenter', (e) => {
      highlightConfig(r);
      tip.show(e, h('div',
        h('b', `#${i + 1} · ${TUNE_HP.map((hp) => `${hp.sym} = ${lvl(r[hp.key])}`).join(', ')}`),
        h('div.mono', `val Macro-F1 ${fmt.num(r.val_macro_f1_mean, 4)} ± ${fmt.num(r.val_macro_f1_std, 4)}`),
        h('div.mono', `min ${fmt.num(r.val_macro_f1_min, 4)} · max ${fmt.num(r.val_macro_f1_max, 4)}`),
        sel && !isSel && h('div', `${fmt.signed(r.val_macro_f1_mean - sel.val_macro_f1_mean, 4)} vs the selected configuration`),
        isSel && h('div', h('b', 'Selected configuration.'))));
    });
    g.addEventListener('pointermove', (e) => tip.move(e));
    g.addEventListener('pointerleave', () => {
      highlightConfig(null);
      tip.hide();
    });
    append(svg, g);
  });
  return svg;
}

function highlightConfig(row) {
  for (const g of el.tuneCells) {
    const match = row != null && TUNE_HP.every((hp) => g.dataset[hp.key] === String(row[hp.key]));
    g.classList.toggle('ab-dim', row != null && !match);
  }
}

function tuningTable(rows) {
  const ranked = [...rows].sort((a, b) => b.val_macro_f1_mean - a.val_macro_f1_mean).map((r, i) => ({ ...r, rank: i + 1 }));
  return sortableTable({
    compact: true,
    rows: ranked,
    initialSort: { key: 'rank', dir: 'asc' },
    rowClass: (r) => (r.selected ? 'ours' : null),
    columns: [
      { key: 'rank', label: '#', align: 'r', render: (r) => h('span.mono', r.rank) },
      ...TUNE_HP.map((hp) => ({ key: hp.key, label: h('span.ab-sym', hp.sym), align: 'r', title: hp.name, render: (r) => h('span.mono', lvl(r[hp.key])) })),
      { key: 'params', label: 'Params', align: 'r', render: (r) => h('span.mono', fmt.int(r.params)) },
      { key: 'val_macro_f1_mean', label: keepHyphens('Val M-F1'), align: 'r', title: 'Mean validation Macro-F1 ± sd over tuning seeds', render: (r) => h('div.ab-num2', h('span', { class: r.selected ? 'ab-strong' : null }, fmt.num(r.val_macro_f1_mean, 4)), h('small', `± ${fmt.num(r.val_macro_f1_std, 4)}`)) },
      { key: 'val_macro_f1_min', label: 'Min', align: 'r', render: (r) => h('span.mono', fmt.num(r.val_macro_f1_min, 3)) },
      { key: 'val_macro_f1_max', label: 'Max', align: 'r', render: (r) => h('span.mono', fmt.num(r.val_macro_f1_max, 3)) },
    ],
  });
}

function renderTuning() {
  if (!el.tune) return;
  const rows = S.b.validation_tuning || [];
  if (!rows.length) {
    mount(el.tune, emptyState('sliders', 'No tuning runs exported', 'validation_tuning is empty in /benchmarks.'));
    return;
  }
  mount(el.tune, S.tuneView === 'grid'
    ? [guard('The tuning grid', () => tuningGrid(rows)), h('div.ab-rank-head.micro', 'All configurations, ranked'), guard('The ranking', () => tuningRanks(rows))]
    : guard('The tuning table', () => tuningTable(rows)));
  if (el.tuneCaption) mount(el.tuneCaption, tuneCaption(rows));
}

function tuneCaption(rows) {
  const src = 'GET /benchmarks · validation_tuning (experiments/lab4_validation_tuning.csv)';
  const key = 'd: token width, p: dropout, γ: focal-loss focusing, β: class-balance factor.';
  if (S.tuneView !== 'grid') {
    return cap(3, null, `${key} One row per configuration, ranked by mean validation Macro-F1 over its tuning seeds (± sd), with the lowest and highest seed. The selected configuration is shaded. Click a header to sort.`, src);
  }
  return cap(3, null, `${key} Top: each cell is the mean over that configuration’s tuning seeds (± sd); darker is higher; the parameter count sits under each d. Bottom: the same ${rows.length} configurations ranked, with ±1 sd whiskers; the shaded band is ±1 sd around the selected one. Hover a row, or a level in Table 2, to light up its cells.`, src);
}

function highlightTune(key, level) {
  for (const g of el.tuneCells) {
    const match = key == null || g.dataset[key] === String(level);
    g.classList.toggle('ab-hl', key != null && match);
    g.classList.toggle('ab-dim', key != null && !match);
  }
}

// Table 2: the average of the configuration means at each level of one hyper-parameter,
// plus a matched-pair count (configurations identical except for this choice).
function marginalList(rows) {
  const lines = [];
  const selRow = rows.find((r) => r.selected);
  for (const hp of TUNE_HP) {
    const levels = tuneLevels(rows, hp.key);
    if (levels.length < 2) continue;
    const means = levels.map((lv) => avg(rows.filter((r) => r[hp.key] === lv).map((r) => r.val_macro_f1_mean)));
    let wins = 0;
    let losses = 0;
    let pairs = 0;
    if (levels.length === 2) {
      for (const r of rows.filter((x) => x[hp.key] === levels[0])) {
        const twin = rows.find((x) => x[hp.key] === levels[1] && TUNE_HP.every((o) => o.key === hp.key || x[o.key] === r[o.key]));
        if (!twin) continue;
        pairs += 1;
        if (r.val_macro_f1_mean > twin.val_macro_f1_mean) wins += 1;
        else if (r.val_macro_f1_mean < twin.val_macro_f1_mean) losses += 1;
      }
    }
    lines.push({ hp, levels, means, best: means.indexOf(Math.max(...means)), wins, losses, pairs, sel: selRow?.[hp.key] });
  }
  if (!lines.length) return null;
  return h('div.ab-marg', lines.map((ln) => {
    let verdictText = null;
    if (ln.pairs) {
      if (ln.wins === ln.losses) verdictText = `no level wins more often (${ln.pairs} matched pairs)`;
      else {
        const winner = ln.wins > ln.losses ? ln.levels[0] : ln.levels[1];
        verdictText = `${ln.hp.sym} = ${lvl(winner)} higher in ${Math.max(ln.wins, ln.losses)} of ${ln.pairs} matched pairs`;
      }
    }
    return h('div.ab-marg-row',
      h('div.ab-marg-name', ln.hp.name),
      h('div.ab-marg-pairs', verdictText || ''),
      h('div.ab-levels', ln.levels.map((lv, i) => h('button.ab-level', {
        type: 'button',
        class: [i === ln.best ? 'best' : null, lv === ln.sel ? 'sel' : null],
        onpointerenter: () => highlightTune(ln.hp.key, lv),
        onpointerleave: () => highlightTune(null),
        onfocus: () => highlightTune(ln.hp.key, lv),
        onblur: () => highlightTune(null),
        title: `Mean over the ${rows.filter((r) => r[ln.hp.key] === lv).length} configurations with ${ln.hp.sym} = ${lvl(lv)}. Hover to light them up in Fig. 3.${lv === ln.sel ? ' This level was selected.' : ''}`,
      }, h('span', `${ln.hp.sym} = ${lvl(lv)}`), h('span.mono', fmt.num(ln.means[i], 4)), lv === ln.sel ? icon('check', 13) : null))));
  }));
}

function protocolBlock(rows) {
  const sorted = [...rows].sort((a, b) => b.val_macro_f1_mean - a.val_macro_f1_mean);
  const sel = rows.find((r) => r.selected);
  const rank = sel ? sorted.indexOf(sel) + 1 : 0;
  const runnerUp = sel ? sorted.find((r) => r !== sel) : null;
  const keys = rows.length ? Object.keys(rows[0]) : [];
  const testCols = keys.filter((k) => /test|accuracy|roc|pr_auc|recall|precision/i.test(k));
  const desc = (r) => TUNE_HP.map((hp) => `${hp.sym} = ${lvl(r[hp.key])}`).join(', ');
  const gap = sel && runnerUp ? sel.val_macro_f1_mean - runnerUp.val_macro_f1_mean : null;
  const within = sel ? rows.filter((r) => r !== sel && Math.abs(r.val_macro_f1_mean - sel.val_macro_f1_mean) <= (sel.val_macro_f1_std || 0)).length : 0;
  return h('div.ab-protocol',
    h('div.ab-lock', icon('lock', 18), h('div',
      h('b', 'The test split was never used for tuning or checkpoint selection. '),
      'Configurations are ranked by mean validation Macro-F1, and every training run keeps the epoch with the best validation Macro-F1 (see "Best epoch" in Table 1, seed-42 view). Test metrics are only reported.')),
    h('ul.ab-checks',
      h(`li.${testCols.length ? 'warn' : 'ok'}`, icon(testCols.length ? 'alert' : 'check', 15), h('span', testCols.length
        ? `The exported tuning table has unexpected columns: ${testCols.join(', ')}.`
        : `The exported tuning table holds ${rows.length} configurations and validation scores only, with no test column.`)),
      sel && h('li.ok', icon('check', 15), h('span', `The selected configuration (${desc(sel)}) ranks ${rank === 1 ? 'first' : `#${rank}`} of ${rows.length} on validation: ${fmt.num(sel.val_macro_f1_mean, 3)} ± ${fmt.num(sel.val_macro_f1_std, 3)}.`)),
      gap != null && h('li.info', icon('info', 15), h('span', `The runner-up (${desc(runnerUp)}) is ${abs3(gap)} lower. `,
        Math.abs(gap) < (sel.val_macro_f1_std || 0)
          ? `That is less than the selected configuration’s own seed sd (${fmt.num(sel.val_macro_f1_std, 3)}), and ${within} of the other ${rows.length - 1} configuration means lie within one sd of it, so the top of the ranking is not sharp.`
          : `That is more than the selected configuration’s own seed sd (${fmt.num(sel.val_macro_f1_std, 3)}).`))));
}

// ------------------------------------------------------------------ error analysis
function pairKey(actual, predicted) {
  return `${actual}>${predicted}`;
}

function casesFor(pair) {
  return (S.b.failure_cases || []).filter((c) => pairKey(c.actual, c.predicted) === pair).map((c) => c.case);
}

function confusionFigure() {
  const pm = S.pm;
  const cls = S.classes;
  const cm = pm.confusion;
  const k = cls.length;
  const n = cm.flat().reduce((a, x) => a + x, 0);
  const err = n - cls.reduce((a, _, i) => a + cm[i][i], 0);
  const rowSum = cm.map((r) => r.reduce((a, x) => a + x, 0));
  const maxOff = Math.max(1, ...cm.flatMap((r, i) => r.filter((_, j) => j !== i)));
  const W = 312;
  const labelW = 90;
  const top = 50;
  const cell = 72;
  const H = top + k * cell + 6;
  const svg = chartSvg(W, H, { label: 'Confusion matrix of the deployed SG-FusionNet on the test split', cls: 'ab-cm ab-svg' });
  append(svg,
    s('text.ab-cm-title', { x: labelW + (k * cell) / 2, y: 13, 'text-anchor': 'middle' }, 'predicted'),
    s('text.ab-cm-title', { x: 11, y: top + (k * cell) / 2, transform: `rotate(-90 11 ${top + (k * cell) / 2})`, 'text-anchor': 'middle' }, 'true outcome'));
  cls.forEach((c, j) => append(svg, s('text.ab-cm-lab', { x: labelW + j * cell + cell / 2, y: top - 10, 'text-anchor': 'middle', style: { fill: classColor(c) } }, c)));
  cls.forEach((c, i) => append(svg, s('text.ab-cm-lab', { x: labelW - 8, y: top + i * cell + cell / 2 + 4, 'text-anchor': 'end', style: { fill: classColor(c) } }, c)));
  el.cmCells.clear();
  cls.forEach((actual, i) => cls.forEach((pred, j) => {
    const v = cm[i][j];
    const x0 = labelW + j * cell;
    const y0 = top + i * cell;
    const diag = i === j;
    const fill = diag ? classSoft(actual) : mix(HEX.card, HEX.ink3, 0.05 + 0.3 * (v / maxOff));
    const pair = pairKey(actual, pred);
    const cases = diag ? [] : casesFor(pair);
    const g = s('g.ab-cm-cell', { class: diag ? 'diag' : 'off', 'data-pair': pair });
    append(g,
      s('rect', { x: x0 + 1.5, y: y0 + 1.5, width: cell - 3, height: cell - 3, rx: 3, fill }),
      s('text.ab-cm-n', { x: x0 + cell / 2, y: y0 + cell / 2 + 5, 'text-anchor': 'middle', style: { fill: diag ? classColor(actual) : HEX.ink } }, fmt.int(v)),
      s('text.ab-cm-p.tech', { x: x0 + cell / 2, y: y0 + cell / 2 + 21, 'text-anchor': 'middle' }, rowSum[i] ? fmt.pct(v / rowSum[i], 1) : ''),
      cases.length ? s('text.ab-cm-case', { x: x0 + cell - 6, y: y0 + 13, 'text-anchor': 'end' }, `#${cases.join(',')}`) : null);
    bindTip(g, () => h('div',
      h('b', diag ? `${actual}: correct` : `True ${actual}, predicted ${pred}`),
      h('div.mono', `${fmt.int(v)} students · ${rowSum[i] ? fmt.pct(v / rowSum[i], 1) : '—'} of true ${actual}`),
      !diag && h('div.mono.tech', `${fmt.pct(v / err, 1)} of all ${err} errors`),
      cases.length ? h('div', `Case${cases.length > 1 ? 's' : ''} ${cases.join(', ')} below.`) : null,
      !diag && h('div.small', 'Click to highlight these cases.')));
    if (!diag) {
      g.setAttribute('tabindex', '0');
      g.setAttribute('role', 'button');
      g.setAttribute('aria-label', `True ${actual} predicted ${pred}: ${v} students. Highlight matching failure cases.`);
      onActivate(g, () => togglePair(pair));
    }
    el.cmCells.set(pair, g);
    append(svg, g);
  }));
  return { svg, n, err, rowSum };
}

function errorCounts() {
  const cm = S.pm?.confusion;
  if (!cm?.length) return null;
  const n = cm.flat().reduce((a, x) => a + x, 0);
  const err = n - cm.reduce((a, r, i) => a + r[i], 0);
  return { n, err };
}

function confusionPanel() {
  const pm = S.pm;
  if (!pm?.confusion?.length) return emptyState('grid', 'No confusion matrix', 'models[proposed].confusion is missing.');
  const cls = S.classes;
  const { svg, n, err } = confusionFigure();
  const cm = pm.confusion;
  const off = [];
  cm.forEach((r, i) => r.forEach((v, j) => { if (i !== j) off.push({ actual: cls[i], pred: cls[j], v, i, j }); }));
  off.sort((a, b) => b.v - a.v);
  const involved = cls.map((c, ci) => ({ c, ci, count: off.filter((o) => o.i === ci || o.j === ci).reduce((a, o) => a + o.v, 0) })).sort((a, b) => b.count - a.count);
  const topCls = involved[0];
  const pc = (c) => pm.per_class?.find((p) => p.class === c);
  const rest = cls.filter((c) => c !== topCls.c);
  const direct = rest.length === 2 ? off.filter((o) => rest.includes(o.actual) && rest.includes(o.pred)).reduce((a, o) => a + o.v, 0) : null;
  const maxV = off[0]?.v || 1;
  el.errRows = off.map((o) => {
    const pair = pairKey(o.actual, o.pred);
    const cases = casesFor(pair);
    return h('button.ab-errrow', { type: 'button', 'data-pair': pair, 'aria-pressed': 'false', onclick: () => togglePair(pair), title: 'Highlight the failure cases of this kind' },
      h('span.ab-err-pair', h(`span.c-${o.actual}`, o.actual), h('span.ab-err-arrow', '→'), h(`span.c-${o.pred}`, o.pred)),
      h('span.ab-err-bar', h('i', { style: { width: `${(o.v / maxV) * 100}%` } })),
      h('span.mono.ab-err-n', fmt.int(o.v)),
      h('span.mono.muted.ab-err-pct', fmt.pct(o.v / err, 0)),
      h('span.ab-err-case', cases.length ? `case ${cases.join(', ')}` : ''));
  });
  const p = pc(topCls.c);
  const big = off[0];
  return h('div.ab-cm-wrap',
    h('div.ab-cm-fig', svg),
    h('div.ab-cm-text',
      h('p.tech', h('b', `${fmt.int(err)} of ${fmt.int(n)}`), ` test students (${fmt.pct(err / n, 1)}) are misclassified by the deployed model.`),
      h('p', h('b', { class: `c-${topCls.c}` }, topCls.c), ` is involved in ${fmt.int(topCls.count)} of the ${fmt.int(err)} mistakes (${pct0(topCls.count / err)}), as the true or the predicted outcome`,
        p ? h('span.tech', `; its recall is ${fmt.num(p.recall, 3)} and its precision ${fmt.num(p.precision, 3)}`) : null, '.'),
      big && h('p.simple-only', 'The most common mistake: ', h('b', { class: `c-${big.actual}` }, big.actual), ' predicted as ', h('b', { class: `c-${big.pred}` }, big.pred), ` (${fmt.int(big.v)} students).`),
      direct != null && h('p.tech', `Direct ${rest[0]} ↔ ${rest[1]} confusions: ${fmt.int(direct)} (${pct0(direct / err)} of errors).`),
      h('div.ab-errlist.tech', h('div.micro', 'Errors by kind, largest first'), el.errRows)));
}

function attentionPanel() {
  const att = S.b.attention;
  if (!att?.groups?.length || !att.by_actual_class) return emptyState('layers', 'No attention summary', 'attention.by_actual_class is missing in /benchmarks.');
  const groups = att.groups;
  const cls = S.classes.filter((c) => Array.isArray(att.by_actual_class[c]));
  const u = 1 / groups.length;
  const diff = S.attnMode === 'diff';
  const W = 440;
  const labelW = 150;
  const top = 44;
  const rowH = 26;
  const colW = (W - labelW - 4) / Math.max(1, cls.length);
  const gateY = top + groups.length * rowH + 20;
  const gate = att.gate_mean_by_actual_class || {};
  const hasGate = cls.some((c) => num(gate[c]) != null);
  const H = hasGate ? gateY + 40 : top + groups.length * rowH + 6;
  const vals = cls.flatMap((c) => att.by_actual_class[c]);
  const maxDev = Math.max(1e-9, ...vals.map((v) => Math.abs(v - u)));
  const support = (c) => S.pm?.per_class?.find((p) => p.class === c)?.support;
  const svg = chartSvg(W, H, { label: 'Attention rollout share of each feature group, by actual class', cls: 'ab-attn ab-svg' });
  append(svg, s('text.ab-attn-n', { x: labelW - 10, y: 31, 'text-anchor': 'end' }, diff ? `pp vs uniform ${fmt.pct(u, 1)}` : '% of rollout'));
  cls.forEach((c, j) => {
    const cx = labelW + j * colW + colW / 2;
    append(svg, s('text.ab-attn-col', { x: cx, y: 15, 'text-anchor': 'middle', style: { fill: classColor(c) } }, c));
    const n = support(c);
    if (n != null) append(svg, s('text.ab-attn-n', { x: cx, y: 31, 'text-anchor': 'middle' }, `n = ${fmt.int(n)}`));
  });
  groups.forEach((g, i) => {
    const y = top + i * rowH;
    const label = s('text.ab-attn-row', { x: labelW - 10, y: y + rowH / 2 + 4, 'text-anchor': 'end' }, groupName(g));
    const fields = (S.schema?.groups || []).find((x) => x.short === g)?.fields || [];
    if (fields.length) bindTip(label, () => h('div', h('b', groupName(g)), h('div', fields.map((f) => fieldLabel(S.schema, f.name)).join(', '))));
    append(svg, label);
    cls.forEach((c, j) => {
      const series = att.by_actual_class[c];
      const v = series[i];
      const tv = (v - u) / maxDev;
      // Light diverging scale: navy tint above uniform, sand tint below; ink stays readable.
      const fill = tv >= 0 ? mix(HEX.card, HEX.accent, 0.05 + 0.4 * tv) : mix(HEX.card, HEX.rule2, 0.25 + 0.6 * -tv);
      const isMax = v === Math.max(...series);
      const x0 = labelW + j * colW;
      const cellG = s('g.ab-attn-cell');
      append(cellG,
        s('rect', { x: x0 + 2, y: y + 1.5, width: colW - 4, height: rowH - 3, rx: 2, fill, class: isMax ? 'max' : null }),
        s('text.ab-attn-v', { x: x0 + colW / 2, y: y + rowH / 2 + 4, 'text-anchor': 'middle', style: { fontWeight: isMax ? 700 : 400 } },
          diff ? fmt.signed((v - u) * 100, 1) : (v * 100).toFixed(1)));
      bindTip(cellG, () => h('div',
        h('b', `${c} students · ${groupName(g)}`),
        h('div.mono', `rollout share ${fmt.pct(v, 1)} (uniform ${fmt.pct(u, 1)}, ${fmt.signed((v - u) * 100, 1)} pp)`),
        isMax && h('div', `The largest share for ${c}.`),
        h('div.small', 'Mean over the test students of this actual class.')));
      append(svg, cellG);
    });
  });
  if (hasGate) {
    append(svg,
      s('line.ab-attn-rule', { x1: 4, x2: W - 4, y1: gateY - 10, y2: gateY - 10 }),
      s('text.ab-attn-row', { x: labelW - 10, y: gateY + 9, 'text-anchor': 'end' }, 'Fusion gate'),
      s('text.ab-attn-n', { x: labelW - 10, y: gateY + 24, 'text-anchor': 'end' }, 'share on attention'));
    cls.forEach((c, j) => {
      const gv = num(gate[c]);
      if (gv == null) return;
      const x0 = labelW + j * colW + 8;
      const w = colW - 16;
      const g = s('g.ab-attn-gate',
        s('rect', { x: x0, y: gateY, width: w * gv, height: 12, rx: 1.5, fill: mix(HEX.card, HEX.accent, 0.7) }),
        s('rect', { x: x0 + w * gv, y: gateY, width: w * (1 - gv), height: 12, rx: 1.5, fill: DENSE }),
        s('text.ab-attn-v', { x: x0 + w / 2, y: gateY + 27, 'text-anchor': 'middle' }, fmt.pct(gv, 1)));
      bindTip(g, () => h('div', h('b', `${c} students · fusion gate`), h('div.mono', `attention ${fmt.pct(gv, 1)} · dense ${fmt.pct(1 - gv, 1)}`), h('div.small', `Mean of the ${S.arch?.proj ? `${S.arch.proj} ` : ''}gate values over test students of this class: h = g ⊙ z_att + (1 − g) ⊙ z_dense.`)));
      append(svg, g);
    });
  }
  // computed notes
  const tops = cls.map((c) => {
    const series = att.by_actual_class[c];
    const i = series.indexOf(Math.max(...series));
    return { c, g: groups[i], v: series[i], lo: Math.min(...series), hi: Math.max(...series) };
  });
  const spread = [...tops].sort((a, b) => (b.hi - b.lo) - (a.hi - a.lo));
  const gates = cls.map((c) => ({ c, v: num(gate[c]) })).filter((x) => x.v != null).sort((a, b) => a.v - b.v);
  return h('div',
    svg,
    h('div.ab-attn-notes',
      h('p', 'Largest share per class: ', tops.map((x, i) => [i ? '; ' : '', h(`b.c-${x.c}`, x.c), ` → ${groupName(x.g)} (${fmt.pct(x.v, 1)})`]), `. Uniform would be ${fmt.pct(u, 1)}.`),
      spread.length > 1 && h('p', `Attention is most concentrated for ${spread[0].c} (${fmt.pct(spread[0].lo, 1)}–${fmt.pct(spread[0].hi, 1)}) and flattest for ${spread[spread.length - 1].c} (${fmt.pct(spread[spread.length - 1].lo, 1)}–${fmt.pct(spread[spread.length - 1].hi, 1)}).`),
      gates.length > 1 && h('p', `On average the fusion gate puts ${fmt.pct(gates[0].v, 1)}–${fmt.pct(gates[gates.length - 1].v, 1)} of the weight on the attention branch (most for ${gates[gates.length - 1].c}) and the rest on the residual dense branch.`),
      h('p.muted', 'Attention shows where the CLS token reads, not why the model decides; screen 01 gives per-student SHAP.')));
}

function parseBaselines(text) {
  return String(text || '').split(/;\s*/).map((part) => {
    const [name, pred] = part.split('=').map((x) => (x || '').trim());
    if (!name || !pred) return null;
    const key = Object.keys(MODEL_SHORT).find((k) => MODEL_SHORT[k] === name) || null;
    return { name, key, pred };
  }).filter(Boolean);
}

function parseNeighbours(text) {
  const parts = String(text || '').split('/').map((x) => Number(x));
  return parts.length === S.classes.length && parts.every(Number.isFinite) ? parts : null;
}

function parseShap(text) {
  return String(text || '').split(/;\s*/).map((part) => {
    const mt = /^(.*)\s\(([+\-−]?\d*\.?\d+)\)\s*$/.exec(part.trim());
    return mt ? { feature: mt[1], value: Number(mt[2].replace('−', '-')) } : null;
  }).filter(Boolean);
}

function recordFacts(rec) {
  if (!rec) return null;
  const sem = (k) => {
    const ap = rec[`Curricular units ${k} sem (approved)`];
    const en = rec[`Curricular units ${k} sem (enrolled)`];
    const gr = rec[`Curricular units ${k} sem (grade)`];
    return ap != null && en != null ? `${fmt.value(ap)}/${fmt.value(en)} passed${gr ? `, grade ${Number(gr).toFixed(1)}` : ''}` : null;
  };
  const facts = [
    ['Sem 1', sem('1st')],
    ['Sem 2', sem('2nd')],
    ['Fees up to date', rec['Tuition fees up to date'] != null ? optionLabel('Tuition fees up to date', rec['Tuition fees up to date']) : null],
    ['Debtor', rec.Debtor != null ? optionLabel('Debtor', rec.Debtor) : null],
    ['Scholarship', rec['Scholarship holder'] != null ? optionLabel('Scholarship holder', rec['Scholarship holder']) : null],
    ['Age', rec['Age at enrollment'] != null ? fmt.value(rec['Age at enrollment']) : null],
  ].filter(([, v]) => v != null);
  return facts.length ? h('dl.ab-facts.tech', facts.map(([k, v]) => h('div', { class: k.startsWith('Sem') ? 'wide' : null }, h('dt', k), h('dd', v)))) : null;
}

function shapList(items, color, maxAbs, title) {
  return h('div.ab-shap',
    h('div.micro', title),
    items.length ? items.map((it) => h('div.ab-shap-row', { title: `${featureLabel(it.feature)}${featureLabel(it.feature) !== it.feature ? ` (${it.feature})` : ''}: SHAP ${fmt.signed(it.value, 3)}` },
      h('span.ab-shap-name', featureLabel(it.feature)),
      h('span.ab-shap-bar', h('i', { style: { width: `${(Math.abs(it.value) / maxAbs) * 100}%`, background: color } })),
      h('span.mono.ab-shap-v', fmt.signed(it.value, 3)))) : h('div.small.muted', 'none recorded'));
}

function loadCase(c) {
  store.setRecord(c.record, { id: `failure-${c.case}`, title: `Failure case ${c.case}`, actual: c.actual, row: c.source_row }, 'ablation');
  ctxRef.navigate('predict');
}

function caseCard(c, shapMax) {
  const pair = pairKey(c.actual, c.predicted);
  const baselines = parseBaselines(c.baseline_predictions);
  const nb = parseNeighbours(c.train_neighbours_D_E_G);
  const nbTotal = nb ? nb.reduce((a, x) => a + x, 0) : 0;
  const ai = S.classes.indexOf(c.actual);
  const forP = parseShap(c.top_shap_for_prediction);
  const against = parseShap(c.top_shap_against_prediction);
  const cause = S.b.failure_root_causes?.[String(c.source_row)];
  const thr = num(S.b.low_confidence_threshold);
  const wrong = num(c.baselines_wrong) ?? baselines.filter((b) => b.pred !== c.actual).length;
  const rest = Math.max(0, 1 - (c.confidence || 0) - (c.p_actual || 0));
  const probBar = h('div.ab-prob',
    h('i', { style: { width: `${c.confidence * 100}%`, background: classColor(c.predicted) } }),
    h('i', { style: { width: `${c.p_actual * 100}%`, background: classColor(c.actual), opacity: 0.55 } }),
    h('i.rest', { style: { width: `${rest * 100}%` } }),
    thr != null && h('span.thr.tech', { style: { left: `${thr * 100}%` } }));
  bindTip(probBar, () => h('div', h('b', 'Predicted probabilities'),
    h('div.mono', `${c.predicted} ${fmt.pct(c.confidence, 1)}  (predicted)`),
    h('div.mono', `${c.actual} ${fmt.pct(c.p_actual, 1)}  (the true outcome)`),
    h('div.mono', `other ${fmt.pct(rest, 1)}`),
    thr != null && h('div.small.tech', `Dashed tick: the ${thr.toFixed(2)} low-confidence threshold.`)));
  const waffle = nb ? h('div.ab-waffle', { role: 'img', 'aria-label': `${nb.join(', ')} of ${nbTotal} nearest training students were ${S.classes.join(', ')}` },
    S.classes.flatMap((cl, i) => [...Array(nb[i])].map(() => h('i', { class: cl === c.actual ? 'true' : null, style: { background: classColor(cl) } })))) : null;
  const why = cause ? h('details.ab-why.simple-only', h('summary', 'Why the model fails here'), h('p', cause)) : null;
  const card = h('article.panel.ab-case', { 'data-case': c.case, 'data-pair': pair, id: `ab-case-${c.case}` },
    h('header.ab-case-head',
      h('span.ab-case-num', `Case ${c.case}`),
      h('span.spacer'),
      baselines.length ? abTag(`${wrong} of ${baselines.length} baselines also wrong`, baselines.map((b) => `${b.name}: ${b.pred}`).join(' · ')) : null),
    h('div.ab-case-verdict',
      h('div', h('div.micro', 'True outcome'), classBadge(c.actual)),
      h('span.ab-case-arrow', '→'),
      h('div', h('div.micro', 'Predicted'), classBadge(c.predicted)),
      h('div.ab-case-conf', h('b.mono', fmt.pct(c.confidence, 1)), h('span.small.muted', 'confidence'))),
    probBar,
    h('div.ab-prob-legend.small.muted.tech',
      h('span', `true class ${fmt.pct(c.p_actual, 1)}`),
      thr != null && h('span', c.confidence >= thr ? `above the ${thr.toFixed(2)} flag threshold: not flagged` : `below ${thr.toFixed(2)}: flagged as low confidence`)),
    baselines.length > 0 && h('div.ab-case-row.tech',
      h('div.micro', `${baselineGroup().name} on this student`),
      h('div.ab-chips', baselines.map((bl) => h(`span.ab-chip${bl.pred === c.actual ? '.right' : ''}`, { title: `${bl.name} predicts ${bl.pred}${bl.pred === c.actual ? ' (correct)' : ''}` },
        h('i', { style: { background: modelColor(bl.key) } }),
        h('span', bl.name),
        h(`b.c-${bl.pred}`, bl.pred),
        icon(bl.pred === c.actual ? 'check' : 'x', 13))))),
    nb && h('div.ab-case-row.tech',
      h('div.micro', `${nbTotal} nearest training students`),
      h('div.ab-nb', waffle,
        h('span.small', h('b.mono', `${ai >= 0 ? nb[ai] : '—'} of ${nbTotal}`), ` share the true outcome; `,
          S.classes.map((cl, i) => `${cl.charAt(0)} ${nb[i]}`).join(' · ')))),
    (forP.length || against.length) ? h('div.ab-shap-grid.tech',
      shapList(forP, classColor(c.predicted), shapMax, `Pushes toward ${c.predicted}`),
      shapList(against, NEGATIVE, shapMax, 'Pushes against it')) : null,
    recordFacts(c.record),
    why,
    cause && h('p.ab-case-cause.tech', h('span.micro', 'Root cause'), cause),
    h('footer.ab-case-foot',
      h('span.mono.muted.small.tech', `test row ${c.source_row}`),
      h('button.btn.btn-sm', { type: 'button', onclick: () => loadCase(c), title: 'Open this student on screen 01 and predict it live' }, icon('arrow', 15), 'Load in Predict')));
  card.addEventListener('pointerenter', () => el.cmCells.get(pair)?.classList.add('ab-hot'));
  card.addEventListener('pointerleave', () => el.cmCells.get(pair)?.classList.remove('ab-hot'));
  return card;
}

function baselineGroup() {
  const bl = (S.b.models || []).filter((m) => m.role === 'baseline');
  const labs = [...new Set(bl.map((m) => m.lab).filter(Boolean))];
  return { n: bl.length, name: labs.length === 1 ? `${labs[0]} baselines` : 'baselines' };
}

function synthesisCard(cases) {
  const thr = num(S.b.low_confidence_threshold);
  const raw = S.b.dataset?.raw_features;
  const bg = baselineGroup();
  const confs = cases.map((c) => c.confidence).filter((x) => num(x) != null);
  const flagged = thr != null ? confs.filter((x) => x < thr).length : null;
  const withBl = cases.map((c) => ({ c, bl: parseBaselines(c.baseline_predictions) })).filter((x) => x.bl.length);
  const same = withBl.filter((x) => x.bl.every((b) => b.pred === x.c.predicted));
  const rest = withBl.filter((x) => !same.includes(x)).map((x) => ({ wrong: x.bl.filter((b) => b.pred !== x.c.actual).length, total: x.bl.length }));
  const mostlyWrong = same.length + rest.filter((r) => r.wrong > r.total / 2).length;
  const nbTrue = cases.map((c) => {
    const nb = parseNeighbours(c.train_neighbours_D_E_G);
    const i = S.classes.indexOf(c.actual);
    return nb && i >= 0 ? { n: nb[i], total: nb.reduce((a, x) => a + x, 0) } : null;
  }).filter(Boolean);
  const minority = nbTrue.filter((x) => x.n < x.total / 2).length;
  const maxTrue = nbTrue.length ? Math.max(...nbTrue.map((x) => x.n)) : null;
  const total = nbTrue[0]?.total;
  const half = Math.ceil(cases.length / 2);
  const allOr = (k, n) => (k === n ? `all ${n}` : `${k} of ${n}`);
  return h('article.panel.sunk.ab-case.ab-synth',
    h('header.ab-case-head', h('span.ab-case-num', `Across the ${cases.length} cases`)),
    h('ul.ab-synth-list',
      confs.length > 0 && h('li.tech', h('b', 'Confident errors. '), `Confidence ${fmt.pct(Math.min(...confs), 0)}–${fmt.pct(Math.max(...confs), 0)}`,
        thr != null ? (flagged === 0
          ? `; none falls below the ${thr.toFixed(2)} threshold, so none would be flagged as low confidence.`
          : `; ${flagged} of ${confs.length} fall below the ${thr.toFixed(2)} threshold and would be flagged as low confidence.`) : '.'),
      withBl.length > 0 && h('li.tech', h('b', 'Shared by the baselines. '),
        `In ${allOr(same.length, withBl.length)} cases all ${bg.n} ${bg.name} make the same mistake`,
        rest.length ? `; in the other${rest.length === 1 ? '' : ` ${rest.length}`}, ${rest.map((r) => `${r.wrong} of ${r.total}`).join(', ')} are wrong.` : '.'),
      nbTrue.length > 0 && h('li.tech', h('b', 'The neighbours disagree with the label. '),
        `Among the ${total} nearest training students, the true outcome is in the minority in ${allOr(minority, nbTrue.length)} cases (at most ${maxTrue} of ${total}).`),
      h('li', mostlyWrong >= half && minority >= half
        ? `Other architectures fail on the same students, and similar training students mostly have a different outcome. These errors look like limits of the ${raw ? `${raw} input fields` : 'input fields'} rather than of one architecture.`
        : 'The cases do not share one pattern; each card gives its own root cause.')),
    h('p.small.muted', 'Click a grey cell in the matrix to highlight the cases of one mistake type.'));
}

function buildCases() {
  const cases = S.b.failure_cases || [];
  if (!cases.length) return emptyState('search', 'No failure cases exported', 'failure_cases is empty in /benchmarks.');
  let shapMax = 1e-6;
  for (const c of cases) for (const it of [...parseShap(c.top_shap_for_prediction), ...parseShap(c.top_shap_against_prediction)]) shapMax = Math.max(shapMax, Math.abs(it.value));
  el.cases = cases.map((c) => guard(`Failure case ${c.case}`, () => caseCard(c, shapMax)));
  return h('div.ab-cases', el.cases, guard('The summary card', () => synthesisCard(cases)));
}

function togglePair(pair) {
  S.pair = S.pair === pair ? null : pair;
  S.focusCase = null;
  (el.cases || []).forEach((c) => c.classList?.remove('ab-focus'));
  markPair();
}

function markPair() {
  for (const [pair, g] of el.cmCells) g.classList.toggle('ab-pick', pair === S.pair);
  (el.errRows || []).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.pair === S.pair)));
  (el.cases || []).forEach((card) => {
    if (!card.dataset?.pair) return;
    card.classList.toggle('ab-match', S.pair != null && card.dataset.pair === S.pair);
    card.classList.toggle('ab-faded', S.pair != null && card.dataset.pair !== S.pair);
  });
  if (el.pairNote) {
    const n = S.pair ? (el.cases || []).filter((c) => c.dataset?.pair === S.pair).length : 0;
    const [a, p] = S.pair ? S.pair.split('>') : [];
    mount(el.pairNote, S.pair
      ? h('span', `Showing true ${a} predicted as ${p}: ${n ? fmt.plural(n, 'case') : 'no case of this kind'}. `,
        h('button.btn.btn-quiet.btn-sm', { type: 'button', onclick: () => togglePair(S.pair) }, 'Clear'))
      : null);
  }
}

function focusCase(n) {
  const card = (el.cases || []).find((c) => c.dataset?.case === String(n));
  (el.cases || []).forEach((c) => c.classList?.toggle('ab-focus', c === card));
  if (!card) return;
  S.focusCase = n;
  reveal(card);
  card.querySelector('details.ab-why')?.setAttribute('open', '');
  // After app.js has reset the scroll position; the card top (its header) lands just below the window edge.
  setTimeout(() => window.scrollTo({ top: Math.max(0, card.getBoundingClientRect().top + window.scrollY - 20), behavior: 'smooth' }), 120);
}

// ------------------------------------------------------------------ state changes
// Keeps ?variant= and ?metric= in step with what is on screen (replaceState: no history entries).
function syncUrl({ keepCase = false } = {}) {
  if (!ctxRef?.isActive() || !S.M) return;
  const q = new URLSearchParams();
  if (S.variant !== S.M.ref.key) q.set('variant', S.variant);
  if (S.metric !== 'macro_f1') q.set('metric', S.metric);
  const kase = keepCase ? new URLSearchParams(location.hash.split('?')[1] || '').get('case') : null;
  if (kase) q.set('case', kase);
  const hash = `#/ablation${q.toString() ? `?${q}` : ''}`;
  if (location.hash !== hash) history.replaceState(null, '', hash);
}

function setVariant(key, { url = true } = {}) {
  if (!S.M?.byKey.has(key)) return;
  const changed = key !== S.variant;
  S.variant = key;
  if (!changed) return;
  updateDiagram();
  markList();
  markChart();
  markTable();
  markTakeaways();
  if (url) syncUrl();
}

function setMetric(key, { url = true } = {}) {
  if (!METRIC[key] || key === VAL_METRIC.key) return;
  const changed = key !== S.metric;
  S.metric = key;
  el.metricSeg?.set(key);
  if (!changed) return;
  updateDiagram();
  updateChart();
  renderList();
  renderTakeaways();
  if (el.diagramCaption) mount(el.diagramCaption, diagramCaption());
  if (el.chartCaption) mount(el.chartCaption, chartCaption());
  if (url) syncUrl();
}

function resolveVariant(raw) {
  if (!raw || !S.M) return null;
  const q = String(raw).trim().toLowerCase();
  const exact = S.M.variants.find((v) => v.key.toLowerCase() === q);
  if (exact) return exact.key;
  const byLetter = S.M.variants.find((v) => v.letter.toLowerCase() === q);
  if (byLetter) return byLetter.key;
  const prefix = S.M.variants.find((v) => v.key.toLowerCase().startsWith(q));
  return prefix ? prefix.key : null;
}

// ?metric= accepts the data key (roc_auc_ovr), the label (ROC-AUC, roc_auc) or a unique prefix (roc).
function resolveMetric(raw) {
  if (!raw) return null;
  const norm = (x) => String(x).trim().toLowerCase().replace(/[\s-]+/g, '_');
  const q = norm(raw);
  const hit = METRICS.find((m) => m.key === q) || METRICS.find((m) => norm(m.label) === q)
    || METRICS.find((m) => m.key.startsWith(q) || norm(m.label).startsWith(q));
  return hit ? hit.key : null;
}

function applyParams(params) {
  if (!params || !S.M) return;
  const m = resolveMetric(params.get('metric'));
  if (m) setMetric(m, { url: false });
  const v = resolveVariant(params.get('variant'));
  if (v) setVariant(v, { url: false });
  const c = params.get('case');
  if (c) focusCase(Number(c));
  // A bare #/ablation (e.g. from the rail) keeps the last state; write it back into the URL.
  syncUrl({ keepCase: true });
}

// Registered on window in the capture phase so that Shift+D can mean "variant D" here
// without also reaching app.js, where any D switches Simple / Detailed.
function onKey(evt) {
  if (!ctxRef?.isActive() || !S.M) return;
  if (typingTarget(evt) || evt.ctrlKey || evt.metaKey || evt.altKey) return;
  if (evt.key.length !== 1) return;
  const k = evt.key.toLowerCase();
  if (k === 'd' ? !evt.shiftKey : evt.shiftKey) return;
  const v = S.M.variants.find((x) => x.letter.toLowerCase() === k);
  if (!v) return;
  evt.preventDefault();
  evt.stopPropagation();
  setVariant(v.key);
}

function onDetailChange() {
  tip.hide();
  if (S.M && el.diagram) updateDiagram();
}

// ------------------------------------------------------------------ layout
function diagramCaption() {
  const a = S.arch;
  const sumNote = a.sum != null && a.sum === S.M.ref.params ? ` Block parameter counts come from the architecture table and sum to the model's ${fmt.int(a.sum)}.` : '';
  return cap(1,
    'The struck-out block is the part the selected variant removes.',
    `SG-FusionNet as trained. A struck block is what the selected variant removes; the callout beside it gives that variant's paired change in ${METRIC[S.metric].word} over ${S.M.seeds.length} seeds. Click a block to remove it, or press ${S.M.variants[0].letter}–${S.M.variants[S.M.variants.length - 1].letter}.${sumNote}`,
    'GET /benchmarks · ablation.variants, ablation.runs, architecture_shapes');
}

function chartCaption() {
  const n = S.M.seeds.length;
  return cap(2, null,
    `Paired change in ${METRIC[S.metric].word} when one component is removed: variant minus the full model trained with the same seed. Bar and diamond: mean over seeds ${seedRange(S.M.seeds)}; whiskers: ±1 sd of the ${n} paired differences; dots: single seeds; ring: the seed-${SINGLE_SEED} run; shaded band: ±1 sd of the full model over its own seeds. p: two-sided paired t-test, df = ${Math.max(1, n - 1)}, not corrected for the ${S.M.variants.length - 1} comparisons. Means are computed from the per-seed runs. Hover a dot to follow that seed through every row.`,
    'GET /benchmarks · ablation.runs, ablation.seed42 (experiments/lab4_ablation_*.csv)');
}

function headBlock() {
  const nLesions = S.M ? S.M.variants.filter((v) => !v.isRef).length : null;
  const nSeeds = S.M?.seeds.length;
  const testRows = S.b?.test_rows;
  const first = S.M?.variants[0]?.letter;
  const last = S.M?.variants[S.M.variants.length - 1]?.letter;
  return pageHead({
    title: 'Ablation study',
    lede: [
      h('span.simple-only', 'We remove one part of SG-FusionNet at a time, retrain it, and see what changes.'),
      S.b?.final_training ? h('span.tech', 'All variants use the Lab 4 training; what the final training adds is measured in its own table below. ') : null,
      h('span.tech', S.M
        ? `${nLesions} lesions of SG-FusionNet, each retrained with ${nSeeds} seeds (${seedRange(S.M.seeds)}). Every delta is paired against the full model trained with the same seed${testRows ? `, on the same ${fmt.int(testRows)} test students` : ''}.`
        : 'What each SG-FusionNet component contributes, and where the deployed model still fails.'),
    ],
    actions: S.M ? [
      h('span.small.muted.ab-keys', { title: `Keys ${first}–${last} pick a variant on this screen. Variant D is Shift+D, because plain D switches Easy / Expert on every screen.` },
        h('kbd', first), '–', h('kbd', last), ' pick a variant'),
      h('button.btn.btn-sm.tech', { type: 'button', onclick: downloadRuns, title: 'All per-seed ablation runs as CSV' }, icon('download', 15), 'Runs CSV'),
    ] : null,
  });
}

function build(root) {
  const M = S.M;
  el.diagramCaption = h('div');
  el.chartCaption = h('div');
  el.takeaways = h('div.ab-takeaways');
  el.seedNote = h('div.ab-seednote', { role: 'note' });
  el.table = h('div');
  el.tune = h('div');
  el.pairNote = h('div.ab-pairnote', { 'aria-live': 'polite' });
  el.tuneCaption = h('div');

  el.metricSeg = segmented(METRICS.map((m) => ({ value: m.key, label: m.label, title: METRIC_HINT[m.key] || m.label })), S.metric, (k) => setMetric(k), { size: 'sm', label: 'Measure shown in the chart' });
  el.metricSeg.classList.add('ab-metricseg');
  el.metricSeg.querySelectorAll('button').forEach((b) => { if (!SIMPLE_METRICS.has(b.dataset.value)) b.classList.add('tech'); });

  // 1. What each part adds: the ablation chart (F4) and the five variants.
  const hero = h('section.panel.ab-hero',
    h('header.panel-head',
      h('div',
        h('h3.panel-title', 'What each part adds'),
        h('div.panel-sub.simple-only', `Change against the full model, averaged over ${M.seeds.length} training runs. Click a row for details.`),
        h('div.panel-sub.tech', `Paired change against the full model with the same seed; seeds ${seedRange(M.seeds)}`)),
      h('div.ab-measure', h('span.micro', 'Measure'), el.metricSeg)),
    h('div.panel-body.ab-hero-body',
      h('div.ab-chart-col', guard('The ablation chart', () => buildChart()), chartLegend(), el.chartCaption),
      h('div.ab-list-col', buildList()),
      h('div.ab-honest-row.simple-only', guard('The note', () => honestNote())),
      h('div.ab-more.tech', el.takeaways, el.seedNote)));

  // 2. Where each part sits: the clickable lesion diagram.
  const diagram = h('section.panel.ab-dia',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'Where each part sits'), h('div.panel-sub', 'Click a block to remove it, click again to put it back'))),
    h('div.panel-body', h('div.ab-diagram', guard('The lesion diagram', () => buildDiagram()), el.diagramCaption)));

  // 3. Every number of every variant (Detailed).
  const modeSeg = segmented([
    { value: 'mean', label: `${M.seeds.length}-seed mean`, title: `Mean over seeds ${seedRange(M.seeds)}` },
    { value: 'seed42', label: `Seed ${SINGLE_SEED} only`, title: 'The single-seed ablation table' },
  ], S.tableMode, (v) => {
    S.tableMode = v;
    renderTable();
  }, { size: 'sm', label: 'Table source' });
  const tablePanel = h('section.panel.flush.ab-table-panel.tech',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'All variants, every metric'), h('div.panel-sub', 'Click a row to select it; click a header to sort')),
      h('div.row', modeSeg, switchCtl('Δ vs A', S.tableDelta, (on) => {
        S.tableDelta = on;
        renderTable();
      }, { title: 'Show metric columns as the change against the full model' }))),
    h('div.panel-body', el.table),
    h('footer.panel-foot', cap(1,
      null,
      `Means and sd over seeds ${seedRange(M.seeds)}, or the seed-${SINGLE_SEED} run alone. Δ is paired against the full model with the same seed; "Below A" counts seeds where the variant's Macro-F1 is lower. Bold Δ: at least ${Math.max(1, M.seeds.length - 1)} of ${M.seeds.length} seeds move in the same direction. A is shaded.`,
      'GET /benchmarks · ablation.runs, ablation.seed42 (experiments/lab4_ablation_runs.csv, lab4_ablation_table.csv)', { label: 'Table' })));

  // 4. How the settings were chosen.
  const tuneRows = S.b.validation_tuning || [];
  const nHp = TUNE_HP.filter((hp) => tuneLevels(tuneRows, hp.key).length > 1).length;
  const tuneSeg = segmented([{ value: 'grid', label: 'Grid' }, { value: 'table', label: 'Table' }], S.tuneView, (v) => {
    S.tuneView = v;
    renderTuning();
  }, { size: 'sm', label: 'Tuning view' });
  const tuning = [
    h('h2.section', 'How the settings were chosen'),
    h('p.section-lede', tuneRows.length
      ? [h('span.simple-only', `${tuneRows.length} combinations of ${nHp} settings were compared on the validation split only; the test split was never used to choose them.`),
        h('span.tech', `Validation-only tuning: ${tuneRows.length} configurations of ${nHp} hyper-parameters, each trained with several seeds and judged on the validation split alone.`)]
      : 'No tuning runs were exported.'),
    tuneRows.length ? h('div.ab-tune-grid.tech',
      h('section.panel',
        h('header.panel-head', h('div', h('h3.panel-title', 'Mean validation Macro-F1'), h('div.panel-sub', 'Darker is higher; the outlined cell was selected')), tuneSeg),
        h('div.panel-body', el.tune, el.tuneCaption)),
      h('section.panel',
        h('header.panel-head', h('div', h('h3.panel-title', 'Selection protocol'), h('div.panel-sub', 'How the configuration was chosen'))),
        h('div.panel-body',
          guard('The protocol', () => protocolBlock(tuneRows)),
          guard('Table 2', () => marginalList(tuneRows)),
          cap(2, null, 'Mean validation Macro-F1 at each level, averaged over the configurations that use it. A matched pair is two configurations that differ only in this choice. The check marks the selected level; hover a level to light up its cells in Fig. 3.', 'computed here from validation_tuning', { label: 'Table' })))) : null,
  ];

  // 5. Where the deployed model still fails.
  const counts = errorCounts();
  const nCases = (S.b.failure_cases || []).length;
  const attnSeg = segmented([{ value: 'share', label: 'Share %' }, { value: 'diff', label: 'vs uniform' }], S.attnMode, (v) => {
    S.attnMode = v;
    mount(el.attn, guard('Fig. 5', () => attentionPanel()));
  }, { size: 'sm', label: 'Attention values' });
  el.attn = h('div');
  mount(el.attn, guard('Fig. 5', () => attentionPanel()));
  const errors = [
    h('h2.section', { id: 'ab-errors' }, 'Where the model still fails'),
    h('p.section-lede', counts
      ? [h('span.simple-only', `The deployed model gets ${fmt.int(counts.err)} of ${fmt.int(counts.n)} test students wrong (${fmt.pct(counts.err / counts.n, 1)}).`),
        h('span.tech', `The deployed model (final training, seed ${SINGLE_SEED}) misclassifies ${fmt.int(counts.err)} of ${fmt.int(counts.n)} test students. Which mistakes dominate, where the model reads, and ${nCases} confident failures traced to a cause.`)]
      : 'Which mistakes dominate, and failures traced to a cause.'),
    h('div.ab-err-grid',
      h('section.panel.ab-cm-panel',
        h('header.panel-head', h('div', h('h3.panel-title', 'Which mistakes are most common'),
          h('div.panel-sub.simple-only', 'Rows: the true outcome. Columns: what the model predicted.'),
          h('div.panel-sub.tech', `SG-FusionNet on the ${fmt.int(S.b.test_rows || 0)} test students`))),
        h('div.panel-body', guard('Fig. 4', () => confusionPanel()),
          cap(4, 'Click a grey cell to highlight its cases below.',
            'Rows: actual outcome; columns: prediction; percentages are of the row. Grey intensity grows with the count; #n marks the failure cases below. Click a cell or a line to highlight those cases.',
            'GET /benchmarks · models[proposed].confusion, per_class'))),
      h('section.panel.tech',
        h('header.panel-head', h('div', h('h3.panel-title', 'Where the model reads, by outcome'), h('div.panel-sub', `Attention rollout of the CLS token over the ${(S.b.attention?.groups || []).length || ''} group tokens`.replace('  ', ' '))), attnSeg),
        h('div.panel-body', el.attn,
          cap(5, null, 'Share of the CLS token’s rollout attention on each feature group, averaged over test students of each actual class; navy tint above uniform, sand below. Bottom row: mean fusion-gate weight on the attention branch.',
            'GET /benchmarks · attention.by_actual_class, attention.gate_mean_by_actual_class')))),
    h('div.ab-cases-head', h('h3.ab-h3', `${nCases} confident mistakes, explained`), el.pairNote),
    guard('The failure cases', () => buildCases()),
    cap(6, null, `Each card: what happened, what SG-FusionNet and the ${baselineGroup().n} ${baselineGroup().name} said, the outcomes of the nearest training students, the strongest SHAP attributions for and against the prediction, and the written root cause. "Load in Predict" opens the student on screen 01.`,
      'GET /benchmarks · failure_cases, failure_root_causes (experiments/lab4_failure_cases.csv)'),
  ];

  const final = S.b.final_training ? guard('The final training', () => finalTraining(S.b.final_training)) : null;
  mount(root,
    headBlock(),
    hero,
    diagram,
    tablePanel,
    final,
    tuning,
    errors);

  renderList();
  updateDiagram();
  mount(el.diagramCaption, diagramCaption());
  mount(el.chartCaption, chartCaption());
  renderTakeaways();
  renderTable();
  renderTuning();
  markPair();
  pageTabs(root, [
    { id: 'parts', label: 'What each part adds', from: hero },
    { id: 'diagram', label: 'Where each part sits', from: diagram },
    { id: 'table', label: 'All numbers', from: tablePanel },
    { id: 'final', label: 'Final training', from: final },
    { id: 'settings', label: 'How the settings were chosen', from: tuning[0] },
    { id: 'mistakes', label: 'Where it still fails', from: errors[0] },
  ], { key: 'ablation' });
}

function buildWithoutAblation(root) {
  // /benchmarks loaded but carries no ablation block: show what is still available.
  mount(root, headBlock(), alertBox({
    kind: 'warn',
    title: 'No ablation results in /benchmarks',
    message: 'The dashboard export has no "ablation" section. Re-run python -m src.export_dashboard and reload.',
  }));
}

async function load(root) {
  mount(root, headBlock(), h('div.stack', skeleton(330), skeleton(300), skeleton(220)));
  try {
    const [b, schema] = await Promise.all([store.need('benchmarks'), store.need('schema').catch(() => null)]);
    S.b = b;
    S.schema = schema;
    S.fields = schema ? fieldIndex(schema) : null;
    S.classes = Array.isArray(b.classes) && b.classes.length ? b.classes : CLASSES;
    S.pm = (b.models || []).find((m) => m.role === 'proposed') || (b.models || [])[0] || null;
    statCache.clear();
    S.M = buildModel(b);
    if (!S.M) {
      buildWithoutAblation(root);
      return;
    }
    S.arch = archInfo(b);
    const params = ctxRef?.params;
    S.variant = resolveVariant(params?.get('variant')) || S.M.ref.key;
    S.metric = resolveMetric(params?.get('metric')) || S.metric;
    build(root);
  } catch (err) {
    if (err?.name !== 'ApiError') throw err;
    mount(root, headBlock(), errorAlert(err, {
      title: 'The ablation results could not be loaded',
      actions: [h('button.btn.btn-sm', { type: 'button', onclick: () => load(root) }, icon('refresh', 15), 'Try again')],
    }));
  }
}

export default {
  async mount(root, ctx) {
    ctxRef = ctx;
    window.addEventListener('keydown', onKey, true);
    window.addEventListener('detailchange', onDetailChange);
    await load(root);
  },

  show(params) {
    applyParams(params);
  },

  hide() {
    tip.hide();
  },
};
