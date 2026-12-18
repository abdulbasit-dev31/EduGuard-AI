// This is the expert version of the screen, always drawn with body.detail set, so .tech parts
// show and .simple-only twins do not. The easy version, the default, is js/easy/architecture.js.
//
// views/architecture.js: screen 06, "Architecture & audit".
//
// Simple level (default)
//   The network as a diagram with short plain block names. Hover or click a block to
//   light its path and read one sentence about it (the strip above the diagram); the
//   arrow keys step from block to block. "Trace a real student" (T) sends a held-out
//   student through POST /predict (explain: true) and animates the values through the
//   blocks: group shares, attention maps, the fusion gate and the outcome chances.
//   A one-line audit summary closes the page.
//
// Detailed level (key D, body.detail)
//   The same diagram drawn tensor by tensor (output shapes, parameter counts, formula),
//   a three-column inspector (shape and recount, explanation and trace facts, code
//   location from GET /audit and the matching ablation result), Fig. 2 parameter budget,
//   Fig. 3 semantic groups, and the full code and weight audit (checks, code map with
//   all GET /audit locations, weight files with SHA-256).
//
// Data: benchmarks.architecture_shapes (the stage table src/architecture_diagram.py
//       records with forward hooks on best_model.pt), GET /audit, /schema, /models,
//       /samples, /health. No number on this screen is typed in by hand.
// URL:  ?block=<stage> preselects a block (stage name, slug or alias: gate, att, dense,
//       fuse, softmax ...), ?trace=1 starts with the trace on, ?area=<code-map area>
//       filters the code map.
// Keys: T toggles the trace; Left / Right step through the blocks (with a block focused,
//       Up / Down, Home and End work too).

import {
  h, s, mount, append, fmt, debounce, CLASSES, MODEL_SHORT, HEX, classColor, mix, isDetail,
  icon, tip, errorAlert, toast, segmented, switchCtl, selectCtl, pageHead, caption, kpi, tag,
  classBadge, emptyState, skeleton, sortableTable, copyText, download, toCsv, typingTarget, pageTabs, reveal,
} from '../dom.js';
import { linear, niceTicks } from '../charts.js';
import { api } from '../api.js';
import { store } from '../store.js';

const RESOURCES = ['benchmarks', 'audit', 'schema', 'models', 'samples', 'health'];
// Colour carries meaning only: navy = the attention branch of our model, a warm neutral
// = its dense branch. Both are derived from the shared palette in dom.js.
const DENSE = mix(HEX.paper3, HEX.ink3, 0.42);
const DENSE_INK = mix(HEX.paper3, HEX.ink3, 0.7);
const DEFAULT_STAGE = 'input';
const VB_W = 1100;
const VB_H = 540;
const SIMPLE_TOP = 36;              // the simple diagram has no header row
const Y = 224;                      // residual stream of the attention branch
const DY = 474;                     // dense branch lane
const HY = 349;                     // fused vector, head and output
const BAR_Y = 306;                  // gate bar
const BAR_H = 130;
const STEP_MS = 300;                // trace animation: time between two stages
const REDUCED = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };

const S = {
  ctx: null,
  ready: false,
  data: {},
  errors: {},
  stages: [],
  stage: new Map(),
  order: [],
  tokenizers: [],
  dims: {},
  total: 0,
  classes: CLASSES,
  selected: DEFAULT_STAGE,
  hoverKey: null,
  trace: false,
  seq: 0,
  busy: false,
  result: null,
  traceError: null,
  input: null,
  stale: false,
  phase: Infinity,
  anim: 0,
  animating: false,
  budgetMode: 'component',
  metric: 'params',
  area: 'All',
  query: '',
  checkedAt: null,
};
const el = { nodes: new Map(), edges: [], refs: null, groupCards: new Map() };

// ------------------------------------------------------------------ small helpers
const slug = (text) => String(text ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');

function dimsOf(shape) {
  const inner = String(shape ?? '').match(/\[([^\]]*)\]/);
  if (!inner) return [];
  return inner[1].split(',').map((t) => t.trim()).filter(Boolean).map((t) => (/^\d+$/.test(t) ? Number(t) : t));
}

function lastDim(shape) {
  const d = dimsOf(shape);
  const v = d[d.length - 1];
  return typeof v === 'number' ? v : null;
}

const compactShape = (shape) => (String(shape ?? '').match(/\[[^\]]*\]/)?.[0] || '').replace(/\s+/g, '');
const shapeNote = (shape) => String(shape ?? '').replace(/\[[^\]]*\]/, '').trim();

function linearIO(op) {
  const m = String(op ?? '').match(/Linear\((\d+)\s*->\s*(\d+)\)/);
  return m ? [Number(m[1]), Number(m[2])] : null;
}

function sameRecord(a, b) {
  try {
    return JSON.stringify(a) === JSON.stringify(b);
  } catch {
    return false;
  }
}

const sourceFromSample = (sample) => ({ id: sample.id, title: sample.title, actual: sample.actual, row: sample.source_row, tag: sample.tag, story: sample.story });
const byName = (name) => S.stages.find((st) => st.name === name) || null;
const ratio = (a, b) => (b ? `${(a / b).toFixed(2)}×` : '—');

function inkOn(hex) {
  const v = parseInt(hex.slice(1), 16);
  const lum = 0.299 * ((v >> 16) & 255) + 0.587 * ((v >> 8) & 255) + 0.114 * (v & 255);
  return lum > 150 ? HEX.ink : HEX.card;
}

// A fill passed here goes into the style attribute: CSS rules beat SVG presentation attributes.
const T = (x, y, str, cls, extra = {}) => {
  const { fill, ...rest } = extra;
  return s('text', { x, y, class: cls || null, ...rest, style: fill ? { fill } : null }, str);
};
const TM = (x, y, str, cls, extra = {}) => T(x, y, str, cls, { 'text-anchor': 'middle', ...extra });

function copyBtn(text, what = text) {
  return h('button.btn.btn-quiet.btn-sm.ar-copy', {
    type: 'button',
    title: `Copy ${what}`,
    'aria-label': `Copy ${what}`,
    onclick: async () => {
      const ok = await copyText(text);
      toast(ok ? `Copied ${what}` : 'Copy failed: the browser blocked the clipboard.', ok ? 'ok' : 'error', 1800);
    },
  }, icon('copy', 15));
}

function retryBtn(names, label = 'Try again') {
  return h('button.btn.btn-sm', {
    type: 'button',
    onclick: async () => {
      await loadAll(names, { force: true });
      renderAll();
      if (S.trace) runTrace();
    },
  }, icon('refresh', 15), label);
}

// ------------------------------------------------------------------ data
async function loadAll(names = RESOURCES, { force = false } = {}) {
  const results = await Promise.allSettled(names.map((n) => (force ? store.refresh(n) : store.need(n))));
  results.forEach((r, i) => {
    const n = names[i];
    if (r.status === 'fulfilled') {
      S.data[n] = r.value;
      delete S.errors[n];
    } else {
      S.errors[n] = r.reason;
      if (force) delete S.data[n];
    }
  });
  if (names.includes('audit') && S.data.audit) S.checkedAt = new Date().toISOString();
}

function buildModel() {
  const bench = S.data.benchmarks;
  const shapes = Array.isArray(bench?.architecture_shapes) ? bench.architecture_shapes : [];
  const schemaGroups = S.data.schema?.groups || [];
  const attGroups = bench?.attention?.groups || [];
  S.classes = Array.isArray(S.data.schema?.classes) && S.data.schema.classes.length ? S.data.schema.classes : CLASSES;
  // The study-progress step has no weights and no block of its own: it is shown as part of the input.
  S.progress = shapes.find((row) => row.stage === 'Study progress') || null;
  S.stages = shapes.filter((row) => row !== S.progress).map((row, index) => ({
    key: slug(row.stage),
    name: String(row.stage),
    operation: String(row.operation ?? ''),
    shape: String(row.output_shape ?? ''),
    params: Number(row.params) || 0,
    index,
  }));
  S.tokenizers = [];
  for (const st of S.stages) {
    const m = st.name.match(/^Tokenizer (\d+)$/);
    if (!m) continue;
    st.tokenIndex = Number(m[1]) - 1;
    st.groupName = st.operation.includes(':') ? st.operation.split(':')[0].trim() : st.name;
    st.io = linearIO(st.operation);
    st.group = schemaGroups.find((g) => g.group === st.groupName) || schemaGroups[st.tokenIndex] || null;
    st.short = st.group?.short || attGroups[st.tokenIndex] || `G${m[1]}`;
    S.tokenizers.push(st);
  }
  S.tokenizers.sort((a, b) => a.tokenIndex - b.tokenIndex);
  if (S.stages.length) {
    S.stages.push({ key: 'loss', name: 'Training loss', operation: 'Class-balanced focal loss on the logits (training only, never run by the server)', shape: '', params: 0, index: S.stages.length, extra: true });
  }
  S.stage = new Map(S.stages.map((st) => [st.key, st]));
  S.order = S.stages.map((st) => st.key);
  S.total = S.stages.reduce((sum, st) => sum + st.params, 0);
  S.dims = deriveDims();
  if (!S.stage.has(S.selected)) S.selected = S.stage.has(DEFAULT_STAGE) ? DEFAULT_STAGE : S.order[0];
}

function deriveDims() {
  const D = lastDim(S.tokenizers[0]?.shape) ?? lastDim(byName('Readout')?.shape);
  const clsDims = dimsOf(byName('CLS')?.shape);
  const mhsaDims = dimsOf(byName('Block 1 MHSA')?.shape);
  const heads = typeof mhsaDims[1] === 'number' ? mhsaDims[1] : null;
  const blocks = new Set(S.stages.map((st) => st.name.match(/^Block (\d+)/)?.[1]).filter(Boolean)).size;
  return {
    N: lastDim(byName('Input')?.shape),
    W: lastDim(S.progress?.output_shape) ?? lastDim(byName('Input')?.shape),
    D,
    G: S.tokenizers.length,
    T: typeof clsDims[1] === 'number' ? clsDims[1] : (S.tokenizers.length ? S.tokenizers.length + 1 : null),
    heads,
    hd: D && heads ? D / heads : null,
    F: lastDim(byName('Block 1 FFN')?.shape),
    H: lastDim(byName('Dense stem')?.shape),
    R: linearIO(byName('Dense residual')?.operation)?.[1] ?? null,
    C: lastDim(byName('Head')?.shape) ?? lastDim(byName('Output')?.shape),
    blocks,
    raw: S.data.schema?.raw_features?.length ?? null,
  };
}

function proposedInfo() {
  const models = S.data.models;
  return models?.models?.find((m) => m.key === models.proposed) || null;
}

// ------------------------------------------------------------------ stage knowledge
function branchOf(key) {
  if (key === 'input') return 'input';
  if (key.startsWith('dense-')) return 'dense';
  if (key === 'fusion-gate' || key === 'fused') return 'fusion';
  if (key === 'head' || key === 'output') return 'head';
  if (key === 'loss') return 'loss';
  return 'att';
}

const BRANCH = {
  input: 'Input', att: 'Attention branch', dense: 'Dense branch', fusion: 'Fusion', head: 'Output', loss: 'Training only',
};

// Plain names. BOX is what the simple diagram prints inside a block; TITLE heads the strip.
const BOX = {
  cls: '+ summary', 'block-1-mhsa': 'Attention', 'block-1-ffn': 'Refine', 'block-2': 'Round 2', readout: 'Summary',
  'dense-stem': 'Read all', 'dense-residual': 'Refine', 'dense-projection': 'Compress', head: 'Scores', output: 'Output',
  loss: 'Training loss',
};
const TITLE = {
  input: 'Student record', tokens: 'Group tokens', cls: 'Summary token', 'block-1-mhsa': 'Attention, round 1',
  'block-1-ffn': 'Refine, round 1', 'block-2': 'Attention and refine, round 2', readout: 'Summary',
  'dense-stem': 'Read all columns', 'dense-residual': 'Refine', 'dense-projection': 'Compress', 'fusion-gate': 'Gate',
  fused: 'Mix', head: 'Scores', output: 'Output', loss: 'Training loss',
};

function plainTitle(st) {
  if (st.tokenIndex != null) return `${st.short} token`;
  return TITLE[st.key] || st.name;
}

// One plain sentence per block. Every number in it comes from the loaded data.
function plainLine(st) {
  const { G, raw } = S.dims;
  if (st.tokenIndex != null) {
    const nf = st.group?.fields?.length;
    return `Turns the ${nf ? `${nf} ` : ''}${st.groupName.toLowerCase()} fields into one token: a short list of numbers that sums up this part of the record.`;
  }
  switch (st.key) {
    case 'input': return `One student's record${raw ? ` of ${raw} fields` : ''}, checked and turned into numbers exactly as during training.${S.progress ? ' It also works out simple facts, such as how many of the units taken were passed.' : ''}`;
    case 'tokens': return `One token per group of related fields${G ? `, ${G} in all` : ''}. The network treats them as a set, so their order does not matter.`;
    case 'cls': return 'An extra token, the same for every student. It holds no student data and collects a summary of all groups during attention.';
    case 'block-1-mhsa': return 'Every token looks at every other token and takes in what is relevant. This is where the groups share information.';
    case 'block-1-ffn': return 'A small network then refines each token on its own.';
    case 'block-2': return 'A second round of attention and refining, so each token can build on what it learned in round 1.';
    case 'readout': return 'Only the summary token is kept: one description of the student, built from all the groups.';
    case 'dense-stem': return 'A second branch reads all the columns at once, without grouping them.';
    case 'dense-residual': return 'It refines that reading, with a shortcut that keeps the original signal.';
    case 'dense-projection': return 'It compresses the result to the size of the attention summary, so the two can be mixed.';
    case 'fusion-gate': return 'For each student, decides how much to take from the attention branch and how much from the dense branch.';
    case 'fused': return 'Mixes the two summaries in the proportions the gate chose.';
    case 'head': return 'Turns the mixed summary into one score per outcome.';
    case 'output': return 'Turns the scores into chances that add up to 100%. The highest chance is the prediction.';
    case 'loss': return 'Used only while training: it gives more weight to the rarer outcomes and to hard students. The model also learns from 15 teacher networks.';
    default: return st.operation;
  }
}

// Code-map symbols that implement each stage (identifiers only; the lines come from GET /audit).
const CODE_FOR = {
  input: ['SharedArtifacts.encode', 'prepare', 'StudyProgress', '_NetworkPredictor._setup'],
  tokenizer: ['GroupTokenizer', 'SGFusionNet.forward'],
  tokens: ['GroupTokenizer', 'SGFusionNet.forward'],
  cls: ['SGFusionNet.forward'],
  'block-1-mhsa': ['MultiHeadSelfAttention', 'TransformerBlock', 'attention_rollout'],
  'block-1-ffn': ['TransformerBlock'],
  'block-2': ['TransformerBlock', 'MultiHeadSelfAttention'],
  readout: ['SGFusionNet.forward', 'attention_rollout'],
  dense: ['ResidualDenseBranch'],
  'fusion-gate': ['GatedFusion'],
  fused: ['GatedFusion', 'SGFusionNet.forward'],
  head: ['SGFusionNet.forward'],
  output: ['SGFusionNet.forward'],
  loss: ['ClassBalancedFocalLoss', 'class_balanced_weights', 'fit', 'train_teacher', 'train_student'],
};
const codeKey = (key) => (key.startsWith('tokenizer-') ? 'tokenizer' : key.startsWith('dense-') ? 'dense' : key);

// Which diagram blocks a code-map symbol belongs to (for code map -> diagram links).
const SYMBOL_STAGES = {
  GroupTokenizer: (k) => k.startsWith('tokenizer-') || k === 'tokens',
  MultiHeadSelfAttention: (k) => k === 'block-1-mhsa' || k === 'block-2',
  TransformerBlock: (k) => k.startsWith('block-'),
  ResidualDenseBranch: (k) => k.startsWith('dense-'),
  GatedFusion: (k) => k === 'fusion-gate' || k === 'fused',
  'SGFusionNet.forward': (k) => ['cls', 'readout', 'head', 'output'].includes(k),
  attention_rollout: (k) => k === 'readout',
  ClassBalancedFocalLoss: (k) => k === 'loss',
  class_balanced_weights: (k) => k === 'loss',
  'SharedArtifacts.encode': (k) => k === 'input',
  StudyProgress: (k) => k === 'input',
  train_teacher: (k) => k === 'loss',
  train_student: (k) => k === 'loss',
};
const stagesForSymbol = (sym) => (SYMBOL_STAGES[sym] ? S.order.filter(SYMBOL_STAGES[sym]) : []);

function variantFor(key) {
  const variants = S.data.benchmarks?.ablation?.variants || [];
  const find = (fn) => variants.find(fn)?.variant || null;
  if (key.startsWith('tokenizer-') || key === 'tokens') return find((v) => v.grouping && v.grouping !== 'semantic');
  if (key === 'block-1-mhsa' || key === 'block-2' || key === 'cls') return find((v) => v.use_attention === false);
  if (key.startsWith('dense-') || key === 'fusion-gate' || key === 'fused') return find((v) => v.use_dense_branch === false);
  if (key === 'loss') return find((v) => v.loss && v.loss !== 'cb_focal');
  return null;
}

function multiseed(variant) {
  return (S.data.benchmarks?.ablation?.multiseed || []).find((r) => r.variant === variant) || null;
}

function noiseVerdict(row) {
  const m = row.delta_macro_f1_mean;
  const sd = row.delta_macro_f1_std;
  if (Math.abs(m) <= sd) return { within: true, text: 'The change is smaller than its seed-to-seed spread (1 sd), so it is within noise.' };
  return { within: false, text: m < 0 ? 'The drop is larger than one standard deviation of the seed-to-seed spread.' : 'The gain is larger than one standard deviation of the seed-to-seed spread.' };
}

// Parameter recount from the dimensions parsed out of the shape table. Shown only when it
// reproduces the hooked count exactly.
function paramCheck(st) {
  const { D, W: N, F, H, R, C } = S.dims;
  const ok = (text, value) => ({ text, value, ok: value === st.params });
  if (st.tokenIndex != null && st.io && D) return ok(`${st.io[0]}×${D} + ${D}`, st.io[0] * D + D);
  if (!D) return null;
  const mhsa = 2 * D + D * 3 * D + 3 * D + D * D + D;
  const ffn = F ? 2 * D + D * F + F + F * D + D : null;
  switch (st.name) {
    case 'CLS': return ok(`1×${D}`, D);
    case 'Block 1 MHSA': return ok(`LN 2×${D} + QKV ${D}×${3 * D}+${3 * D} + out ${D}×${D}+${D}`, mhsa);
    case 'Block 1 FFN': return ffn == null ? null : ok(`LN 2×${D} + ${D}×${F}+${F} + ${F}×${D}+${D}`, ffn);
    case 'Block 2': return ffn == null ? null : ok(`MHSA ${fmt.int(mhsa)} + FFN ${fmt.int(ffn)}`, mhsa + ffn);
    case 'Readout': return ok(`LN 2×${D}`, 2 * D);
    case 'Dense stem': return N && H ? ok(`${N}×${H} + ${H}`, N * H + H) : null;
    case 'Dense residual': return H && R ? ok(`LN 2×${H} + ${H}×${R}+${R} + ${R}×${H}+${H}`, 2 * H + H * R + R + R * H + H) : null;
    case 'Dense projection': return H ? ok(`LN 2×${H} + ${H}×${D}+${D}`, 2 * H + H * D + D) : null;
    case 'Fusion gate': return ok(`${2 * D}×${D} + ${D}`, 2 * D * D + D);
    case 'Head': return C ? ok(`LN 2×${D} + ${D}×${D}+${D} + ${D}×${C}+${C}`, 2 * D + D * D + D + D * C + C) : null;
    default: return null;
  }
}

// The technical explanation shown in the Detailed inspector.
function explain(st) {
  const { N, W, D, G, T: tokens, heads, hd, F, H, R, C, blocks, raw } = S.dims;
  const v = (x) => (x == null ? '?' : String(x));
  const lowConf = S.data.models?.low_confidence_threshold ?? S.data.schema?.low_confidence_threshold;
  if (st.tokenIndex != null) {
    const nf = st.group?.fields?.length;
    return `Only the ${v(st.io?.[0])} encoded columns of “${st.groupName}”${nf ? ` (${nf} raw ${nf === 1 ? 'field' : 'fields'})` : ''} reach this layer. One Linear layer maps them to a single ${v(D)}-dimensional token, so the token summarises one domain of the record. Each group has its own weights, which is why the groups with many one-hot columns cost the most parameters.`;
  }
  switch (st.key) {
    case 'input':
      return `One student arrives as ${v(raw)} raw fields. After validation, the preprocessor fitted on the training split one-hot encodes the categorical codes (rare codes merged) and standardises every other field, giving ${v(N)} columns.${W > N ? ` The network then adds ${W - N} study-progress values, such as units passed divided by units taken, so ${W} numbers go on. They are fixed arithmetic with no weights.` : ''} Both branches read this vector: each tokenizer takes its group's slice, the dense branch takes all of it.`;
    case 'tokens':
      return `The ${v(G)} group tokens are stacked into a sequence of ${v(G)} vectors of width ${v(D)}. No positional encoding is added, so the order of the groups carries no information: attention treats the tokens as a set.`;
    case 'cls':
      return `A learned ${v(D)}-d vector, the same for every student, is placed in front of the group tokens, giving ${v(tokens)} tokens. It holds no student data itself. Over ${v(blocks)} rounds of attention it gathers a summary of the groups, and the readout keeps only this token.`;
    case 'block-1-mhsa':
      return `The tokens are layer-normalised, then each of the ${v(heads)} heads (${v(hd)} dimensions each) scores every token against every other and mixes their values with softmax weights: one ${v(tokens)}×${v(tokens)} map per head. Row i of a map shows where token i reads from. The result is added back to the stream. Attention is the only operation in this branch where tokens exchange information; the FFN works on each token separately.`;
    case 'block-1-ffn':
      return `A feed-forward network applied to each token separately, with the same weights for all ${v(tokens)} tokens: LayerNorm, widen ${v(D)}→${v(F)} with GELU, project back to ${v(D)}, and add the result to the stream.`;
    case 'block-2':
      return `A second pre-LayerNorm block with its own weights: attention with ${v(heads)} heads, then the token-wise FFN, each followed by a residual add. Its heads see tokens that have already mixed once, so a token can use what another token gathered in block 1.`;
    case 'readout':
      return `A final LayerNorm over all ${v(tokens)} tokens, then only the CLS token is kept: a ${v(D)}-d summary a of the groups. The group tokens are dropped here. Attention rollout through both blocks measures how much each group fed this token.`;
    case 'dense-stem':
      return `The dense branch ignores the groups and reads all ${v(W)} columns at once. This Linear layer maps them to ${v(H)} units.`;
    case 'dense-residual':
      return `One pre-LayerNorm residual block: LayerNorm, widen ${v(H)}→${v(R)} with GELU, project back to ${v(H)}, then add the block's input back. The skip keeps the stem's features available even where the block learns little.`;
    case 'dense-projection':
      return `LayerNorm and a Linear map down to ${v(D)}, so the dense summary d has the same width as the attention summary a and the two can be mixed channel by channel.`;
    case 'fusion-gate':
      return `The gate reads both summaries side by side ([a ; d], ${D ? 2 * D : '?'} values) and returns ${v(D)} numbers between 0 and 1 through a sigmoid, g ∈ (0,1)^${v(D)}. Near 1, that channel follows the attention branch; near 0, the dense branch. It is recomputed for every student, so the mix depends on the input.`;
    case 'fused':
      return `Channel by channel, h = g·a + (1 − g)·d. There are no weights here; the gate has already chosen the mix. The mean of g over the ${v(D)} channels is the attention share that the API reports with each prediction.`;
    case 'head':
      return `LayerNorm, Linear ${v(D)}→${v(D)}, GELU, dropout (inactive at inference), then Linear ${v(D)}→${v(C)}: one logit per outcome.`;
    case 'output':
      return `Softmax turns the ${v(C)} logits into probabilities that sum to 1; the largest is the prediction.${lowConf != null ? ` Below ${fmt.pct(lowConf, 0)} the API flags the prediction as low confidence.` : ''} The network itself returns logits: the predictor in src/inference.py applies the softmax, and the training loss works on the logits.`;
    case 'loss':
      return 'Used only during training; the server never runs it. Each class is weighted by (1 − β)/(1 − βⁿ) for its n training students (Cui et al.), rescaled to sum to the number of classes, and students the network already classifies well are down-weighted by (1 − p)^γ (focal loss, Lin et al.). This is half of the final training signal. The other half is self-distillation: the network also learns from the average opinion of 15 earlier SG-FusionNets, each asked only about students it was not trained on.';
    default:
      return st.operation;
  }
}

function lossWeights() {
  const counts = S.data.benchmarks?.dataset?.split_counts?.train;
  const selected = (S.data.benchmarks?.validation_tuning || []).find((r) => r.selected);
  const beta = selected?.class_balance_beta;
  if (!counts || beta == null) return null;
  const ns = S.classes.map((c) => Number(counts[c]));
  if (ns.some((n) => !(n > 0))) return null;
  const raw = ns.map((n) => (1 - beta) / (1 - beta ** n));
  const sum = raw.reduce((a, b) => a + b, 0);
  return { beta, gamma: selected.focal_gamma, rows: S.classes.map((c, i) => ({ cls: c, n: ns[i], w: (raw[i] / sum) * S.classes.length })) };
}

// ------------------------------------------------------------------ stepping order
// Simple: the eight tokenizers are one step ("Group tokens"); they stay clickable.
function stepOrder() {
  return isDetail() ? S.order : S.order.filter((k) => !k.startsWith('tokenizer-'));
}

function stepFrom(key, dir) {
  const order = stepOrder();
  if (!order.length) return key;
  if (dir === Infinity) return order[order.length - 1];
  if (dir === -Infinity) return order[0];
  const i = order.indexOf(key);
  if (i >= 0) return order[Math.max(0, Math.min(order.length - 1, i + dir))];
  const at = S.order.indexOf(key);
  const found = dir > 0 ? order.find((k) => S.order.indexOf(k) > at) : [...order].reverse().find((k) => S.order.indexOf(k) < at);
  return found || key;
}

// ------------------------------------------------------------------ trace data helpers
function relevanceAt(i) {
  const ex = S.result?.explanation;
  const st = S.tokenizers[i];
  if (!ex || !st) return null;
  const g = (ex.groups || []).find((x) => x.group === st.groupName || x.short === st.short);
  if (g && Number.isFinite(g.relevance)) return g.relevance;
  const v = ex.group_attention_rollout?.[st.short];
  return Number.isFinite(v) ? v : null;
}

function topGroups(n) {
  return S.tokenizers.map((t, i) => ({ t, rel: relevanceAt(i) })).filter((r) => r.rel != null).sort((a, b) => b.rel - a.rel).slice(0, n);
}

function testMean(cls, short) {
  const att = S.data.benchmarks?.attention;
  const idx = (att?.groups || []).indexOf(short);
  const v = idx >= 0 ? att?.by_actual_class?.[cls]?.[idx] : null;
  return Number.isFinite(v) ? v : null;
}

function groupShap(st) {
  const contrib = S.result?.explanation?.all_contributions;
  const fields = st?.group?.fields;
  if (!contrib || !fields) return null;
  let sum = 0;
  let top = null;
  for (const f of fields) {
    const v = Number(contrib[f.name]);
    if (!Number.isFinite(v)) continue;
    sum += v;
    if (!top || Math.abs(v) > Math.abs(top.v)) top = { label: f.label, v };
  }
  return { sum, top };
}

function headSummary(layer, head) {
  const ex = S.result?.explanation;
  const map = ex?.attention_maps?.[layer]?.[head];
  const labels = ex?.attention_tokens || [];
  if (!map?.[0]) return null;
  const row = map[0];
  let best = 1;
  for (let j = 2; j < row.length; j++) if (row[j] > row[best]) best = j;
  return { token: labels[best] || `token ${best}`, weight: row[best], self: row[0] };
}

// The group the CLS row reads most, averaged over the heads of one block.
function clsFocus(layer) {
  const ex = S.result?.explanation;
  const heads = ex?.attention_maps?.[layer];
  const labels = ex?.attention_tokens || [];
  const n = heads?.[0]?.[0]?.length || 0;
  if (!n) return null;
  let best = -1;
  let bestV = -1;
  for (let j = 1; j < n; j++) {
    const v = heads.reduce((a, hm) => a + (Number(hm?.[0]?.[j]) || 0), 0) / heads.length;
    if (v > bestV) {
      bestV = v;
      best = j;
    }
  }
  return best > 0 ? { token: labels[best] || `token ${best}`, weight: bestV } : null;
}

function currentInput() {
  if (store.record && Object.keys(store.record).length) {
    const src = store.source;
    const label = src?.title ? `${src.title}${src.edited ? ' (edited)' : ''}` : 'Record loaded on 01 Predict';
    return { record: store.record, label, actual: src?.edited ? null : src?.actual || null, row: src?.row ?? null, id: src?.edited ? null : src?.id || null };
  }
  const samples = S.data.samples;
  if (samples?.default) {
    const match = (samples.students || []).find((st) => sameRecord(st.record, samples.default));
    return { record: samples.default, label: match ? match.title : 'Default sample', actual: match?.actual || null, row: match?.source_row ?? null, id: match?.id || null };
  }
  return null;
}

// ------------------------------------------------------------------ trace
async function runTrace() {
  if (!S.trace) return;
  const seq = ++S.seq;
  const input = currentInput();
  S.input = input;
  if (!input) {
    S.busy = false;
    S.result = null;
    S.traceError = { code: 'no_record', message: 'No student record is available: the samples could not be loaded and no record is stored.', hint: 'Load a student on screen 01 Predict, then come back.' };
    afterTrace();
    return;
  }
  S.busy = true;
  S.traceError = null;
  renderTraceBar();
  renderStrip();
  try {
    const res = await api.post('/predict', { model: S.data.models?.proposed || 'sg_fusionnet', record: input.record, explain: true, top_k: 8 });
    if (seq !== S.seq) return;
    S.result = res;
  } catch (err) {
    if (seq !== S.seq) return;
    S.result = null;
    S.traceError = err;
  }
  S.busy = false;
  afterTrace();
}

const traceSoon = debounce(() => runTrace(), 200);

function afterTrace() {
  if (S.trace && S.result) animateTrace();
  else {
    S.anim += 1;
    S.animating = false;
    S.phase = Infinity;
    paintTrace();
  }
  renderTraceBar();
  renderInspector();
  paintGroups();
}

function setTrace(on, { sync = true } = {}) {
  S.trace = !!on;
  el.traceSwitch?.set(S.trace);
  el.diagramPanel?.classList.toggle('ar-tracing', S.trace);
  if (S.trace) {
    runTrace();
  } else {
    S.seq += 1;
    S.busy = false;
    S.traceError = null;
    afterTrace();
  }
  if (sync) syncUrl();
}

function onRecord({ origin } = {}) {
  if (!S.ready) return;
  renderTraceControls();
  if (origin === 'architecture' || !S.trace) return;
  if (S.ctx?.isActive()) traceSoon();
  else S.stale = true;
}

function renderTraceControls() {
  const host = el.selectHost;
  if (!host) return;
  const students = S.data.samples?.students || [];
  const cur = currentInput();
  const options = [{ value: 'current', label: cur ? `Current: ${cur.label}` : 'Current record' }];
  for (const st of students) options.push({ value: st.id, label: `${st.title} (${st.actual})`, group: 'Held-out test students' });
  const value = cur?.id && students.some((st) => st.id === cur.id) && store.record ? cur.id : 'current';
  const select = selectCtl(options, value, (v) => {
    if (v === 'current') {
      if (S.trace) runTrace();
      else setTrace(true);
      return;
    }
    const sample = students.find((st) => st.id === v);
    if (!sample) return;
    store.setRecord(sample.record, sourceFromSample(sample), 'architecture');
    if (S.trace) runTrace();
    else setTrace(true);
  }, { 'aria-label': 'Student to trace', title: 'Student to trace (shared with screens 01, 02 and 07)' });
  mount(host, select);
}

function renderTraceBar() {
  const bar = el.traceBar;
  if (!bar) return;
  bar.classList.toggle('busy', S.busy);
  bar.classList.toggle('is-off', !S.trace);
  if (!S.trace) {
    mount(bar, h('span.ar-tb-off', icon('eye', 15),
      h('span', 'Trace is off. Switch it on (or press ', h('kbd', 'T'), ') to send one held-out student through the stored weights with POST /predict and paint the values onto the blocks.')));
    return;
  }
  if (S.traceError) {
    const actions = [
      h('button.btn.btn-sm', { type: 'button', onclick: () => runTrace() }, icon('refresh', 15), 'Try again'),
      h('button.btn.btn-sm', { type: 'button', onclick: () => S.ctx?.navigate('predict') }, 'Open 01 Predict'),
    ];
    const first = S.data.samples?.students?.[0];
    if (first) {
      actions.splice(1, 0, h('button.btn.btn-sm', {
        type: 'button',
        onclick: () => {
          store.setRecord(first.record, sourceFromSample(first), 'architecture');
          runTrace();
        },
      }, `Trace “${first.title}” instead`));
    }
    mount(bar, errorAlert(S.traceError, { title: 'The trace could not run', actions }));
    return;
  }
  const inp = S.input || currentInput();
  const r = S.result;
  if (!r) {
    mount(bar, h('span.ar-tb-busy', icon('clock', 15), `Sending ${inp?.label || 'the current record'} through the network…`));
    return;
  }
  const ex = r.explanation || {};
  const g = ex.attention_branch_gate_mean;
  const low = r.uncertainty?.low_confidence;
  mount(bar,
    h('span.ar-tb-item', h('span.muted', 'Tracing'), h('b', inp?.label || 'current record'),
      inp?.actual ? [h('span.muted', 'actual'), classBadge(inp.actual)] : null,
      inp?.row != null ? h('span.muted.mono.tech', `row ${inp.row}`) : null),
    h('span.ar-tb-item', h('span.muted', 'predicted'), classBadge(r.prediction), h('b.mono', fmt.pct(r.confidence, 1)),
      low ? tag('low confidence', 'warn') : null),
    g != null ? h('span.ar-tb-item.tech', { title: 'Mean fusion gate over the channels: the share taken from the attention branch' },
      h('span.muted', 'gate mean'), h('b.mono', fmt.num(g, 3))) : null,
    h('span.ar-tb-item.muted.mono.tech', `${fmt.ms(r.server_ms)} server · ${fmt.ms(r._roundTripMs)} round trip`),
    r.input_fingerprint ? h('span.ar-tb-item.muted.mono.tech', { title: 'SHA-256 prefix of the encoded input' }, `input ${r.input_fingerprint}`) : null,
    S.busy ? h('span.ar-tb-item.muted', icon('clock', 14), 'updating…') : null,
    h('span.ar-tb-spacer'),
    h('button.btn.btn-quiet.btn-sm.ar-replay', { type: 'button', title: 'Play the trace animation again', onclick: () => animateTrace() }, icon('play', 12), 'Replay'));
}

// ------------------------------------------------------------------ Fig. 1: the diagram
function arrowHead(x, y, dir) {
  const a = 4.4;
  const b = 3.4;
  const pts = {
    r: [[x - a, y - b], [x - a, y + b]],
    l: [[x + a, y - b], [x + a, y + b]],
    d: [[x - b, y - a], [x + b, y - a]],
    u: [[x - b, y + a], [x + b, y + a]],
  }[dir];
  return s('path', { class: 'ah', d: `M${x} ${y}L${pts[0][0]} ${pts[0][1]}L${pts[1][0]} ${pts[1][1]}Z` });
}

const plus = (cx, cy) => s('g', { class: 'ar-add' },
  s('circle', { cx, cy, r: 6 }),
  s('path', { d: `M${cx - 3.2} ${cy}H${cx + 3.2}M${cx} ${cy - 3.2}V${cy + 3.2}` }));

function ariaFor(st) {
  if (!isDetail()) return `${plainTitle(st)}. ${plainLine(st)}`;
  return `${st.name}. ${st.operation}. ${st.shape ? `Output ${st.shape}. ` : ''}${fmt.int(st.params)} parameters.`;
}

function buildDiagram() {
  const detail = isDetail();
  el.nodes = new Map();
  el.edges = [];
  const refs = { tokens: [], maps: [[], []], strip: [], probs: {}, gate: {}, detail };
  el.refs = refs;
  const d = S.dims;
  const tks = S.tokenizers;
  const step = 320 / Math.max(1, tks.length);
  const rh = step - 4;
  const top = (i) => 86 + i * step;
  const mid = (i) => top(i) + rh / 2;
  const st = (name) => byName(name) || { params: null, shape: '', operation: '' };
  const P = (x) => (x == null ? '' : fmt.int(x));
  const y0 = detail ? 0 : SIMPLE_TOP;
  const RX = detail ? 616 : 612;     // readout box; a little wider in simple for its name
  const RW = detail ? 56 : 64;

  const svg = s('svg', {
    class: ['ar-svg', 'ar-diagram', detail ? 'is-detail' : 'is-simple'], viewBox: `0 ${y0} ${VB_W} ${VB_H - y0}`, role: 'group', tabindex: '-1',
    'aria-label': `SG-FusionNet architecture in ${S.order.length} blocks. Each block is a button; the arrow keys step through them.`,
  });
  const L = { back: s('g'), edges: s('g'), deco: s('g', { 'aria-hidden': 'true' }), nodes: s('g') };
  append(svg, L.back, L.edges, L.deco, L.nodes);

  const node = (key, cls, kids, { focus = true } = {}) => {
    const stage = S.stage.get(key);
    if (!stage) return null;
    const g = s('g', {
      class: ['ar-node', cls], 'data-key': key, 'data-tip': `node:${key}`,
      tabindex: focus ? '0' : null, role: focus ? 'button' : null,
      'aria-label': focus ? ariaFor(stage) : null, 'aria-pressed': focus ? 'false' : null,
    }, kids);
    if (!el.nodes.has(key)) el.nodes.set(key, []);
    el.nodes.get(key).push(g);
    L.nodes.append(g);
    return g;
  };
  const edge = (path, from, to, { label, lx, ly, arrows = [], cls, dash, note } = {}) => {
    const index = el.edges.length;
    const shown = detail && label;
    const g = s('g', { class: ['ar-edge', cls], 'data-tip': shown ? `edge:${index}` : null },
      s('path', { d: path, 'stroke-dasharray': dash || null }),
      arrows.map(([x, yy, dir]) => arrowHead(x, yy, dir)),
      shown ? TM(lx, ly, label, 'lbl') : null);
    el.edges.push({ node: g, from, to, label, note });
    L.edges.append(g);
  };

  // header row, legends and backgrounds
  if (detail) {
    [[52, `${tks.length} groups`], [147, 'Linear'], [215, 'Tokens'], [426, d.blocks ? `Transformer × ${d.blocks}` : 'Transformer'],
      [644, 'Readout'], [782, 'Fusion'], [924, 'Head'], [1041, 'Output']].forEach(([x, t]) => L.back.append(TM(x, 23, t, 't-head')));
    L.back.append(
      s('path', { class: 'ar-hair', d: 'M6 33H1094' }),
      T(6, 506, 'Grey figures: trainable parameters', 't-legend'),
      T(6, 524, 'Edge labels: output shape, B = batch', 't-legend'),
      TM(782, 525, 'h = g⊙a + (1−g)⊙d', 't-formula'));
  }
  L.back.append(
    s('rect', { class: 'ar-band-dense', x: 244, y: 424, width: 432, height: 110, rx: 6 }),
    T(254, 525, detail ? 'Residual dense branch: all encoded columns, no groups' : 'Dense branch', 't-lane'),
    s('rect', { class: 'ar-band-fuse', x: 720, y: 196, width: 124, height: 308, rx: 6 }),
    s('rect', { class: 'ar-frame', x: 300, y: 56, width: 116, height: 324, rx: 6 }),
    T(307, 71, detail ? 'Block 1 · pre-LN' : 'Round 1', 't-frame'),
  );

  // input
  const input = st('Input');
  const inKids = [s('rect', { class: 'box', x: 6, y: 46, width: 92, height: 356, rx: 5 })];
  if (detail) inKids.push(TM(52, 61, compactShape(input.shape) || '—', 't-mono t-strong'), TM(52, 76, d.W > d.N ? `+ ${d.W - d.N} ratios` : 'encoded', 't-dim'));
  else inKids.push(TM(52, 62, 'Student', 't-title'), TM(52, 79, 'record', 't-title'));
  tks.forEach((t, i) => {
    inKids.push(s('g', { 'data-tip': `grp:${i}` },
      s('rect', { class: 'cell', x: 10, y: top(i), width: 84, height: rh, rx: 3 }),
      detail
        ? [TM(52, mid(i) - 2, t.short, 't-name'), TM(52, mid(i) + 13, t.group ? fmt.plural(t.group.fields.length, 'field') : '', 't-dim')]
        : TM(52, mid(i) + 4.5, t.short, 't-name')));
  });
  node('input', 'in', inKids);

  // CLS: learnable parameter, prepended to the tokens
  const cls = st('CLS');
  if (S.stage.has('cls')) {
    node('cls', 'att', [
      s('rect', { class: 'box', x: 110, y: 46, width: 74, height: 36, rx: 3 }),
      detail ? [TM(147, 61, '+ CLS', 't-name'), TM(147, 76, P(cls.params), 't-mono t-dim')] : TM(147, 68.5, BOX.cls, 't-name'),
    ]);
    node('cls', 'att cls-cell', [
      s('rect', { class: 'box cls-fill', x: 196, y: 46, width: 38, height: 36, rx: 3 }),
      detail ? TM(215, 68.5, 'CLS', 't-cls') : null,
    ], { focus: false });
    edge('M184 64H196', ['cls'], ['cls'], { arrows: [[196, 64, 'r']] });
  }

  // tokenizers and tokens
  const tokKids = [s('rect', { class: 'box frame', x: 193, y: 83, width: 44, height: 322, rx: 4 })];
  tks.forEach((t, i) => {
    node(t.key, 'att tk', [
      s('rect', { class: 'box', x: 110, y: top(i), width: 74, height: rh, rx: 3 }),
      detail
        ? [TM(147, mid(i) - 2, t.io ? `${t.io[0]}→${t.io[1]}` : '—', 't-mono'), TM(147, mid(i) + 13, P(t.params), 't-mono t-dim')]
        : s('path', { class: 'ar-chev', d: `M144 ${mid(i) - 5}l6 5l-6 5` }),
    ]);
    edge(`M98 ${mid(i)}H110`, ['input'], [t.key], { arrows: [[110, mid(i), 'r']] });
    edge(`M184 ${mid(i)}H196`, [t.key], ['tokens'], { arrows: [[196, mid(i), 'r']] });
    const rect = s('rect', { class: 'tok', x: 196, y: top(i), width: 38, height: rh, rx: 3 });
    const txt = TM(215, mid(i) + 4.5, detail ? `t${i + 1}` : '', 't-mono t-tok');
    refs.tokens.push({ rect, txt, idle: detail ? `t${i + 1}` : '' });
    tokKids.push(s('g', { 'data-tip': `tok:${i}` }, rect, txt));
  });
  node('tokens', 'att', tokKids);
  L.back.append(detail ? TM(215, 420, compactShape(st('Tokens').shape), 't-mono t-dim') : TM(172, 424, 'Group tokens', 't-title t-under'));

  // block 1: stream at Y, MHSA above, FFN below, two residual adds
  const streamShape = compactShape(cls.shape) || compactShape(st('Block 2').shape);
  L.deco.append(s('path', { class: 'ar-bracket', d: 'M237 48H240V402H237' }));
  edge(`M240 ${Y}H316M316 ${Y}V205`, ['tokens', 'cls'], ['block-1-mhsa'], { label: streamShape, lx: 270, ly: Y - 7, arrows: [[316, 204, 'u']], note: 'Group tokens plus CLS enter block 1.' });
  edge(`M316 ${Y}H346`, ['tokens', 'cls'], ['block-1-mhsa']);
  edge('M352 204V218', ['block-1-mhsa'], ['block-1-ffn'], { arrows: [[352, 218, 'd']] });
  edge(`M358 ${Y}H366M366 ${Y}V244`, ['block-1-mhsa'], ['block-1-ffn'], { arrows: [[366, 244, 'd']] });
  edge(`M366 ${Y}H394`, ['block-1-mhsa'], ['block-1-ffn']);
  edge('M400 244V230', ['block-1-ffn'], ['block-2'], { arrows: [[400, 230, 'u']] });
  edge(`M406 ${Y}H480`, ['block-1-ffn'], ['block-2'], { label: streamShape, lx: 448, ly: Y - 7, arrows: [[480, Y, 'r']], note: 'The residual stream keeps its shape through each block.' });
  L.deco.append(plus(352, Y), plus(400, Y));

  const mh = st('Block 1 MHSA');
  node('block-1-mhsa', 'att', detail ? [
    s('rect', { class: 'box', x: 306, y: 80, width: 104, height: 124, rx: 4 }),
    TM(358, 98, 'LN → MHSA', 't-title'),
    TM(358, 114, d.heads ? `${d.heads} heads × ${d.hd}` : 'self-attention', 't-dim'),
    glyphs(0, 358, 121, 2.2, 4, 5),
    TM(358, 162, compactShape(mh.shape), 't-mono'),
    TM(358, 180, P(mh.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 306, y: 80, width: 104, height: 124, rx: 4 }),
    TM(358, 128, BOX['block-1-mhsa'], 't-title'),
    glyphs(0, 358, 140, 2.2, 4, 5),
  ]);
  const ff = st('Block 1 FFN');
  node('block-1-ffn', 'att', detail ? [
    s('rect', { class: 'box', x: 306, y: 244, width: 104, height: 124, rx: 4 }),
    TM(358, 263, 'LN → FFN', 't-title'),
    TM(358, 280, d.D && d.F ? `${d.D}→${d.F}→${d.D}` : '', 't-mono'),
    TM(358, 296, 'GELU', 't-dim'),
    TM(358, 324, shapeNote(ff.shape) || 'output', 't-dim'),
    TM(358, 340, compactShape(ff.shape), 't-mono'),
    TM(358, 358, P(ff.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 306, y: 244, width: 104, height: 124, rx: 4 }),
    TM(358, 310.5, BOX['block-1-ffn'], 't-title'),
  ]);

  // block 2 and readout
  const b2 = st('Block 2');
  node('block-2', 'att', detail ? [
    s('rect', { class: 'box', x: 480, y: 128, width: 72, height: 192, rx: 4 }),
    TM(516, 148, 'Block 2', 't-title'),
    TM(516, 165, 'MHSA+FFN', 't-dim'),
    TM(516, 181, 'pre-LN', 't-dim'),
    glyphs(1, 516, 191, 2.4, 2, 5),
    TM(516, 263, compactShape(b2.shape), 't-mono'),
    TM(516, 281, P(b2.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 480, y: 128, width: 72, height: 192, rx: 4 }),
    TM(516, 198, BOX['block-2'], 't-title'),
    glyphs(1, 516, 212, 2.4, 2, 5),
  ]);
  edge(`M552 ${Y}H${RX}`, ['block-2'], ['readout'], { label: compactShape(b2.shape), lx: 584, ly: Y - 7, arrows: [[RX, Y, 'r']] });
  const ro = st('Readout');
  node('readout', 'att', [
    s('rect', { class: 'box', x: RX, y: 194, width: RW, height: 60, rx: 4 }),
    detail
      ? [TM(644, 213, 'Readout', 't-name'), TM(644, 229, 'LN, CLS', 't-dim'), TM(644, 246, P(ro.params), 't-mono t-dim')]
      : TM(644, 228.5, BOX.readout, 't-name'),
  ]);

  // fusion: a from the top, d from the bottom, gate, gate strip, mix node
  edge(`M${RX + RW} ${Y}H756V239M756 ${Y}H822V334`, ['readout'], ['fusion-gate', 'fused'], { label: compactShape(ro.shape), lx: 698, ly: Y - 7, arrows: [[756, 239, 'd'], [822, 334, 'd']], note: 'a: the attention summary (CLS readout).' });
  if (detail) L.deco.append(TM(789, Y - 7, 'a', 't-port'), TM(789, DY + 18, 'd', 't-port'));
  const gt = st('Fusion gate');
  const bar = s('g', { 'data-tip': 'gatebar' }, s('rect', { class: 'split-bg', x: 744, y: BAR_Y, width: 24, height: BAR_H }));
  refs.gate.a = s('rect', { class: 'split-a', x: 744, y: BAR_Y, width: 24, height: 0 });
  refs.gate.d = s('rect', { class: 'split-d', x: 744, y: BAR_Y + BAR_H, width: 24, height: 0 });
  bar.append(refs.gate.a, refs.gate.d);
  const gm = S.data.benchmarks?.attention?.gate_mean_by_actual_class;
  if (detail && gm) {
    S.classes.forEach((c) => {
      if (Number.isFinite(gm[c])) bar.append(s('path', { class: 'split-tick', d: `M769 ${BAR_Y + BAR_H * gm[c]}h6`, stroke: classColor(c) }));
    });
  }
  refs.gate.idle = detail ? '—' : '';
  refs.gate.txt = TM(756, BAR_Y + BAR_H + 15, refs.gate.idle, detail ? 't-mono' : 't-mono t-navy');
  node('fusion-gate', 'fuse', [
    s('rect', { class: 'box', x: 730, y: 240, width: 52, height: 218, rx: 4 }),
    TM(756, 259, 'Gate', 't-title'),
    detail ? [TM(756, 276, 'σ(·)', 't-dim'), TM(756, 293, P(gt.params), 't-mono t-dim')] : null,
    bar,
    refs.gate.txt,
  ]);
  const D = d.D;
  if (detail && D) {
    const ch = 218 / D;
    const stripKids = [s('rect', { class: 'box frame', x: 788, y: 238, width: 16, height: 222, rx: 2 })];
    for (let i = 0; i < D; i++) {
      const r = s('rect', { class: 'gs', x: 790, y: 240 + i * ch, width: 12, height: Math.max(1, ch - 0.8), 'data-tip': `gate:${i}` });
      refs.strip.push(r);
      stripKids.push(r);
    }
    node('fusion-gate', 'fuse', stripKids, { focus: false });
    edge(`M782 ${HY}H788`, ['fusion-gate'], ['fused']);
    edge(`M804 ${HY}H808`, ['fusion-gate'], ['fused'], { arrows: [[808, HY, 'r']] });
  } else {
    edge(`M782 ${HY}H808`, ['fusion-gate'], ['fused'], { arrows: [[808, HY, 'r']] });
  }
  node('fused', 'fuse', [
    s('circle', { class: 'box', cx: 822, cy: HY, r: 14 }),
    TM(822, HY + 4, 'mix', 't-dim'),
  ]);

  // head, output, training loss
  edge(`M836 ${HY}H898`, ['fused'], ['head'], { label: compactShape(st('Fused').shape), lx: 867, ly: HY - 7, arrows: [[898, HY, 'r']], note: 'h: the fused vector.' });
  const hd = st('Head');
  node('head', 'head', detail ? [
    s('rect', { class: 'box', x: 898, y: 321, width: 52, height: 56, rx: 4 }),
    TM(924, 340, 'Head', 't-title'),
    TM(924, 356, 'MLP', 't-dim'),
    TM(924, 371, P(hd.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 898, y: 321, width: 52, height: 56, rx: 4 }),
    TM(924, 353.5, BOX.head, 't-name'),
  ]);
  edge(`M950 ${HY}H988`, ['head'], ['output'], { label: compactShape(hd.shape), lx: 968, ly: HY - 9, arrows: [[988, HY, 'r']], note: 'Logits, one per outcome.' });
  const outKids = [
    s('rect', { class: 'box', x: 988, y: 270, width: 106, height: 158, rx: 4 }),
    T(996, 290, detail ? 'Softmax' : BOX.output, 't-title'),
    detail ? T(1087, 290, 'P', 't-dim t-it', { 'text-anchor': 'end' }) : null,
  ];
  S.classes.forEach((c, i) => {
    const y = 316 + i * 36;
    const name = T(996, y, c, 't-class', { fill: classColor(c) });
    const val = T(1087, y, detail ? '—' : '', 't-mono', { 'text-anchor': 'end' });
    const fill = s('rect', { class: 'pbar', x: 996, y: y + 5, width: 0, height: 6, rx: 1, fill: classColor(c) });
    refs.probs[c] = { name, val, fill };
    outKids.push(s('g', { 'data-tip': `prob:${c}` },
      name, val, s('rect', { class: 'pbar-bg', x: 996, y: y + 5, width: 91, height: 6, rx: 1 }), fill));
  });
  node('output', 'head', outKids);
  if (S.stage.has('loss')) {
    edge('M1041 428V451', ['output'], ['loss'], { arrows: [[1041, 452, 'd']], cls: 'train', dash: '3 3' });
    node('loss', 'loss', [
      s('rect', { class: 'box dashed', x: 988, y: 452, width: 106, height: 46, rx: 4 }),
      T(996, 471, detail ? 'CB focal loss' : BOX.loss, 't-name'),
      T(996, 488, 'training only', 't-dim t-it'),
    ]);
  }

  // dense branch
  const stem = st('Dense stem');
  const res = st('Dense residual');
  const proj = st('Dense projection');
  edge(`M52 402V${DY}H258`, ['input'], ['dense-stem'], { label: compactShape(S.progress?.output_shape || input.shape), lx: 150, ly: DY - 7, arrows: [[258, DY, 'r']], cls: 'dense', note: 'The whole encoded row, ungrouped.' });
  node('dense-stem', 'dense', detail ? [
    s('rect', { class: 'box', x: 258, y: 444, width: 82, height: 60, rx: 4 }),
    TM(299, 462, 'Stem', 't-title'),
    TM(299, 478, d.W && d.H ? `${d.W}→${d.H}` : '', 't-mono'),
    TM(299, 495, P(stem.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 258, y: 444, width: 82, height: 60, rx: 4 }),
    TM(299, 478.5, BOX['dense-stem'], 't-title'),
  ]);
  edge(`M340 ${DY}H404`, ['dense-stem'], ['dense-residual'], { label: compactShape(stem.shape), lx: 365, ly: DY - 7, arrows: [[404, DY, 'r']], cls: 'dense' });
  edge(`M392 ${DY}V434H530V468`, ['dense-stem'], ['dense-residual'], { label: 'skip', lx: 461, ly: 429, arrows: [[530, 468, 'd']], cls: 'dense skip', note: 'Identity path around the residual block.' });
  node('dense-residual', 'dense', detail ? [
    s('rect', { class: 'box', x: 404, y: 444, width: 112, height: 60, rx: 4 }),
    TM(460, 462, 'Residual block', 't-title'),
    TM(460, 478, d.H && d.R ? `LN · ${d.H}→${d.R}→${d.H}` : '', 't-mono'),
    TM(460, 495, P(res.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 404, y: 444, width: 112, height: 60, rx: 4 }),
    TM(460, 478.5, BOX['dense-residual'], 't-title'),
  ]);
  edge(`M516 ${DY}H524`, ['dense-residual'], ['dense-projection'], { cls: 'dense' });
  L.deco.append(plus(530, DY));
  edge(`M536 ${DY}H584`, ['dense-residual'], ['dense-projection'], { label: compactShape(res.shape), lx: 560, ly: DY - 7, arrows: [[584, DY, 'r']], cls: 'dense' });
  node('dense-projection', 'dense', detail ? [
    s('rect', { class: 'box', x: 584, y: 444, width: 80, height: 60, rx: 4 }),
    TM(624, 462, 'Project', 't-title'),
    TM(624, 478, d.H && d.D ? `LN · ${d.H}→${d.D}` : '', 't-mono'),
    TM(624, 495, P(proj.params), 't-mono t-dim'),
  ] : [
    s('rect', { class: 'box', x: 584, y: 444, width: 80, height: 60, rx: 4 }),
    TM(624, 478.5, BOX['dense-projection'], 't-title'),
  ]);
  edge(`M664 ${DY}H756V459M756 ${DY}H822V364`, ['dense-projection'], ['fusion-gate', 'fused'], { label: compactShape(proj.shape), lx: 692, ly: DY - 7, arrows: [[756, 459, 'u'], [822, 364, 'u']], cls: 'dense', note: 'd: the dense summary.' });

  wireDiagram(svg);
  return svg;
}

// Small attention-map glyphs (heads × T × T cells). Drawn only when the shape table gives T and heads.
function glyphs(layer, cx, y0, cell, cols, gap) {
  const n = S.dims.T;
  const heads = S.dims.heads;
  if (!n || !heads) return [];
  const size = n * cell;
  const across = Math.min(cols, heads);
  const width = across * size + (across - 1) * gap;
  const out = [];
  for (let hd = 0; hd < heads; hd++) {
    const x0 = cx - width / 2 + (hd % cols) * (size + gap);
    const y = y0 + Math.floor(hd / cols) * (size + gap);
    const g = s('g', { class: 'ar-glyph', 'data-tip': `map:${layer}:${hd}` },
      s('rect', { class: 'glyph-bg', x: x0 - 1, y: y - 1, width: size + 2, height: size + 2 }));
    const cells = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const r = s('rect', { class: 'gc', x: x0 + j * cell, y: y + i * cell, width: cell + 0.06, height: cell + 0.06 });
        cells.push(r);
        g.append(r);
      }
    }
    el.refs.maps[layer][hd] = cells;
    out.push(g);
  }
  return out;
}

let tipKey = null;

function wireDiagram(svg) {
  svg.addEventListener('pointermove', (e) => {
    const n = e.target.closest?.('.ar-node');
    const key = n?.dataset.key || null;
    if (key !== S.hoverKey) {
      S.hoverKey = key;
      setHover(key ? [key] : null, { path: true });
    }
    const t = e.target.closest?.('[data-tip]');
    const raw = t?.dataset.tip || null;
    if (!raw) {
      if (tipKey) tip.hide();
      tipKey = null;
      return;
    }
    if (raw !== tipKey) {
      tipKey = raw;
      let content = tipFor(raw);
      if (!content && key && raw !== `node:${key}`) content = tipFor(`node:${key}`);
      if (content) tip.show(e, content);
      else tip.hide();
    } else {
      tip.move(e);
    }
  });
  svg.addEventListener('pointerleave', () => {
    S.hoverKey = null;
    setHover(null);
    tip.hide();
    tipKey = null;
  });
  svg.addEventListener('click', (e) => {
    const n = e.target.closest?.('.ar-node');
    if (n) select(n.dataset.key);
  });
  svg.addEventListener('focusin', (e) => {
    const n = e.target.closest?.('.ar-node');
    if (n && !S.hoverKey && n.matches(':focus-visible')) setHover([n.dataset.key], { path: true });
  });
  svg.addEventListener('focusout', () => {
    if (!S.hoverKey) setHover(null);
  });
  svg.addEventListener('keydown', (e) => {
    const n = e.target.closest?.('.ar-node');
    if (!n) return;
    const key = n.dataset.key;
    let next = null;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      select(key);
      return;
    }
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') next = stepFrom(key, 1);
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') next = stepFrom(key, -1);
    else if (e.key === 'Home') next = stepFrom(key, -Infinity);
    else if (e.key === 'End') next = stepFrom(key, Infinity);
    if (next) {
      e.preventDefault();
      select(next);
      focusNode(next);
    }
  });
}

function focusNode(key) {
  const g = (el.nodes.get(key) || []).find((n) => n.getAttribute('tabindex') === '0');
  try {
    g?.focus({ preventScroll: true });
  } catch {
    g?.focus();
  }
}

// Everything upstream and downstream of a block (the training loss only for itself).
function pathOf(key) {
  const set = new Set([key]);
  const down = [key];
  while (down.length) {
    const k = down.shift();
    for (const e of el.edges) {
      if (!e.from.includes(k)) continue;
      for (const t of e.to) {
        if (set.has(t) || (t === 'loss' && key !== 'loss')) continue;
        set.add(t);
        down.push(t);
      }
    }
  }
  const up = [key];
  while (up.length) {
    const k = up.shift();
    for (const e of el.edges) {
      if (!e.to.includes(k)) continue;
      for (const f of e.from) {
        if (set.has(f)) continue;
        set.add(f);
        up.push(f);
      }
    }
  }
  return set;
}

// The blocks to light for one block: its whole path when that path is a real subset of the
// network (a branch), else only its direct neighbours (input, gate, mix, head, output).
function lightSet(key) {
  const path = pathOf(key);
  const all = S.order.filter((k) => k !== 'loss').every((k) => path.has(k));
  if (!all) return { keys: path, path: true };
  const near = new Set([key]);
  for (const e of el.edges) {
    if (e.from.includes(key) || e.to.includes(key)) {
      e.from.forEach((k) => near.add(k));
      e.to.forEach((k) => near.add(k));
    }
  }
  return { keys: near, path: false, key };
}

function edgeLit(e, light) {
  if (light.path) return e.from.some((k) => light.keys.has(k)) && e.to.some((k) => light.keys.has(k));
  return e.from.includes(light.key) || e.to.includes(light.key);
}

function setHover(keys, { path = false } = {}) {
  const hot = new Set(keys || []);
  let near = new Set();
  if (path && hot.size === 1) {
    const light = lightSet([...hot][0]);
    near = light.keys;
    for (const e of el.edges) e.node.classList.toggle('on', edgeLit(e, light));
  } else {
    for (const e of el.edges) {
      const on = e.from.some((k) => hot.has(k)) || e.to.some((k) => hot.has(k));
      e.node.classList.toggle('on', on);
      if (on) {
        e.from.forEach((k) => near.add(k));
        e.to.forEach((k) => near.add(k));
      }
    }
  }
  for (const [key, nodes] of el.nodes) {
    nodes.forEach((n) => {
      n.classList.toggle('hot', hot.has(key));
      n.classList.toggle('near', near.has(key) && !hot.has(key));
    });
  }
  el.svg?.classList.toggle('hovering', hot.size > 0);
  for (const [key, card] of el.groupCards) card.classList.toggle('hot', hot.has(key));
}

function select(key, { sync = true } = {}) {
  if (!S.stage.has(key)) return;
  S.selected = key;
  const light = lightSet(key);
  for (const [k, nodes] of el.nodes) {
    nodes.forEach((n) => {
      n.classList.toggle('sel', k === key);
      n.classList.toggle('onpath', light.keys.has(k) && k !== key);
      if (n.hasAttribute('aria-pressed')) n.setAttribute('aria-pressed', String(k === key));
    });
  }
  for (const e of el.edges) e.node.classList.toggle('sel', edgeLit(e, light));
  renderInspector();
  for (const [k, card] of el.groupCards) {
    card.classList.toggle('sel', k === key);
    card.querySelector('.ar-group-btn')?.setAttribute('aria-pressed', String(k === key));
  }
  if (sync) syncUrl();
}

function scrollToDiagram() {
  reveal(el.diagramPanel);
  el.diagramPanel?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function showInDiagram(keys) {
  if (!keys.length) return;
  select(keys[0]);
  scrollToDiagram();
}

// ------------------------------------------------------------------ tooltips
// Simple: a plain name and one sentence. Detailed: operation, shape and parameters.
function tipFor(key) {
  const [kind, a, b] = key.split(':');
  const detail = isDetail();
  const traced = S.trace && S.result && S.phase === Infinity;
  const ex = traced ? S.result.explanation : null;
  if (kind === 'node') {
    const st = S.stage.get(a);
    if (!st) return null;
    if (!detail) return h('div.ar-tip-plain', h('b', plainTitle(st)), h('div', plainLine(st)));
    return h('div',
      h('b', st.name),
      h('div', st.operation),
      h('div.mono', `${st.shape || 'no tensor at inference'} · ${fmt.int(st.params)} params`),
      h('div.ar-tip-hint', 'Click for code location and details'));
  }
  if (kind === 'grp') {
    const t = S.tokenizers[Number(a)];
    if (!t) return null;
    return h('div.ar-tip-plain',
      h('b', t.groupName),
      t.group ? h('div', t.group.fields.map((f) => f.label).join(', ')) : null,
      detail ? h('div.mono', `${t.group ? fmt.plural(t.group.fields.length, 'raw field') : ''} → ${t.io ? t.io[0] : '?'} encoded columns`) : null);
  }
  if (kind === 'tok') {
    const i = Number(a);
    const t = S.tokenizers[i];
    if (!t) return null;
    const rel = ex ? relevanceAt(i) : null;
    if (!detail) {
      if (rel == null) return null;
      return h('div.ar-tip-plain', h('b', t.groupName), h('div', `${fmt.pct(rel, 0)} of the summary for this student`));
    }
    const actual = S.input?.actual;
    const tm = actual ? testMean(actual, t.short) : null;
    return h('div',
      h('b', `Token ${i + 1}: ${t.short}`),
      h('div.mono', `[B, ${S.dims.D ?? '?'}] from ${t.groupName}`),
      rel != null ? h('div', 'Rollout share for this student: ', h('b', fmt.pct(rel, 1)), S.dims.G ? ` (uniform ${fmt.pct(1 / S.dims.G, 1)})` : '') : h('div.ar-tip-hint', 'Turn on the trace to see how much the CLS token draws on this group.'),
      tm != null ? h('div', `Test-set mean for actual ${actual} students: ${fmt.pct(tm, 1)}`) : null);
  }
  if (kind === 'map') {
    if (!detail) return null;
    const layer = Number(a);
    const head = Number(b);
    const sum = ex ? headSummary(layer, head) : null;
    return h('div',
      h('b', `Block ${layer + 1}, head ${head + 1}`),
      h('div', `${S.dims.T ?? '?'}×${S.dims.T ?? '?'} attention weights; row = token that reads, column = token read.`),
      sum ? h('div', 'The CLS row puts most weight on ', h('b', sum.token), ` (${fmt.pct(sum.weight, 1)}); ${fmt.pct(sum.self, 1)} stays on CLS.`) : h('div.ar-tip-hint', 'Turn on the trace to fill the map for one student.'));
  }
  if (kind === 'gate') {
    const i = Number(a);
    const v = ex?.gate_values?.[i];
    return h('div',
      h('b', `Gate channel ${i + 1}`),
      v != null ? h('div.mono', `g = ${fmt.num(v, 3)}: ${fmt.pct(v, 0)} attention, ${fmt.pct(1 - v, 0)} dense`) : h('div.ar-tip-hint', `Turn on the trace to see the ${S.dims.D ?? ''} gate values for one student.`));
  }
  if (kind === 'gatebar') {
    const g = ex?.attention_branch_gate_mean;
    if (!detail) {
      if (!Number.isFinite(g)) return null;
      return h('div.ar-tip-plain', h('b', 'Gate'), h('div', `${fmt.pct(g, 0)} from the attention branch (navy), ${fmt.pct(1 - g, 0)} from the dense branch.`));
    }
    const gm = S.data.benchmarks?.attention?.gate_mean_by_actual_class;
    return h('div',
      h('b', 'Mean gate (attention share)'),
      g != null ? h('div.mono', `this student: ${fmt.num(g, 3)} attention · ${fmt.num(1 - g, 3)} dense`) : h('div.ar-tip-hint', 'Turn on the trace to fill the bar.'),
      gm ? h('div', 'Ticks: test-set mean by actual class, ', S.classes.filter((c) => Number.isFinite(gm[c])).map((c) => `${c} ${fmt.num(gm[c], 3)}`).join(', ')) : null);
  }
  if (kind === 'prob') {
    const p = S.trace && S.phase === Infinity ? S.result?.probabilities?.[a] : null;
    if (!detail) return p != null ? h('div.ar-tip-plain', h('b', a), h('div', `${fmt.pct(p, 1)} chance`)) : null;
    return h('div', h('b', `P(${a})`), p != null ? h('div.mono', fmt.pct(p, 2)) : h('div.ar-tip-hint', 'Turn on the trace to see the probabilities.'));
  }
  if (kind === 'edge') {
    const e = el.edges[Number(a)];
    if (!e) return null;
    const from = e.from.map((k) => S.stage.get(k)?.name).filter(Boolean).join(' + ');
    return h('div', h('b', e.label), h('div', `Output of ${from || 'the previous stage'}`), e.note ? h('div', e.note) : null);
  }
  return null;
}

// ------------------------------------------------------------------ trace painting
// The animation reveals the values stage by stage; S.phase is the last stage shown.
const FLOW = [
  ['input'],
  ['tokenizers', 'tokens', 'cls', 'dense-stem'],
  ['block-1-mhsa', 'block-1-ffn', 'dense-residual'],
  ['block-2', 'dense-projection'],
  ['readout'],
  ['fusion-gate'],
  ['fused', 'head'],
  ['output'],
];
const PH = { tokens: 1, map0: 2, map1: 3, gate: 5, probs: 7 };

function paintTrace() {
  const refs = el.refs;
  if (!refs || !el.svg) return;
  tipKey = null;
  const r = S.trace ? S.result : null;
  const ex = r?.explanation || null;
  const ph = r ? S.phase : -1;
  const shown = (p) => ph >= p;
  el.svg.classList.toggle('traced', !!ex && shown(PH.tokens));

  const rels = S.tokenizers.map((_, i) => (ex ? relevanceAt(i) : null));
  const known = rels.filter((v) => v != null);
  const maxRel = known.length ? Math.max(...known) : 1;
  refs.tokens.forEach(({ rect, txt, idle }, i) => {
    const v = rels[i];
    rect.style.transitionDelay = S.animating ? `${i * 45}ms` : '';
    if (v == null || !shown(PH.tokens)) {
      rect.style.fill = '';
      txt.textContent = idle;
      txt.style.fill = '';
      return;
    }
    const t = maxRel > 0 ? v / maxRel : 0;
    rect.style.fill = mix(HEX.card, HEX.accent, 0.08 + 0.82 * t);
    txt.textContent = fmt.pct(v, 0);
    txt.style.fill = t > 0.55 ? HEX.card : HEX.ink;
  });

  refs.maps.forEach((heads, layer) => {
    const on = shown(layer === 0 ? PH.map0 : PH.map1);
    heads.forEach((cells, hd) => {
      const flat = on ? ex?.attention_maps?.[layer]?.[hd]?.flat?.() || null : null;
      const mx = flat ? Math.max(...flat, 1e-9) : 1;
      cells.forEach((c, k) => {
        c.style.fill = flat && Number.isFinite(flat[k]) ? mix(HEX.card, HEX.accent, flat[k] / mx) : '';
      });
    });
  });

  const g = shown(PH.gate) ? ex?.attention_branch_gate_mean : null;
  if (Number.isFinite(g)) {
    refs.gate.a.setAttribute('height', String(BAR_H * g));
    refs.gate.d.setAttribute('y', String(BAR_Y + BAR_H * g));
    refs.gate.d.setAttribute('height', String(BAR_H * (1 - g)));
    refs.gate.txt.textContent = refs.detail ? fmt.num(g, 2) : fmt.pct(g, 0);
  } else {
    refs.gate.a.setAttribute('height', '0');
    refs.gate.d.setAttribute('y', String(BAR_Y + BAR_H));
    refs.gate.d.setAttribute('height', '0');
    refs.gate.txt.textContent = refs.gate.idle;
  }
  const gv = shown(PH.gate) ? ex?.gate_values || null : null;
  refs.strip.forEach((c, i) => {
    c.style.transitionDelay = S.animating ? `${i * 12}ms` : '';
    c.style.fill = gv && Number.isFinite(gv[i]) ? mix(DENSE, HEX.accent, gv[i]) : '';
  });

  for (const c of S.classes) {
    const ref = refs.probs[c];
    if (!ref) continue;
    const p = shown(PH.probs) ? r?.probabilities?.[c] : null;
    const has = Number.isFinite(p);
    ref.val.textContent = has ? fmt.pct(p, 1) : (refs.detail ? '—' : '');
    ref.fill.setAttribute('width', String(has ? 91 * p : 0));
    const pred = has && r.prediction === c;
    ref.name.classList.toggle('t-pred', pred);
    ref.val.classList.toggle('t-pred', pred);
  }
}

function flowKeys(keys) {
  return new Set(keys.flatMap((k) => (k === 'tokenizers' ? S.tokenizers.map((t) => t.key) : [k])));
}

function pulse(keys) {
  const set = flowKeys(keys);
  const targets = [];
  for (const k of set) (el.nodes.get(k) || []).forEach((n) => targets.push(n));
  for (const e of el.edges) if (e.to.some((k) => set.has(k)) && !e.to.includes('loss')) targets.push(e.node);
  targets.forEach((n) => {
    n.classList.remove('flow');
    // restart the CSS animation on nodes that pulse twice in a row
    void n.getBoundingClientRect();
    n.classList.add('flow');
  });
  setTimeout(() => targets.forEach((n) => n.classList.remove('flow')), 700);
}

function animateTrace() {
  const token = ++S.anim;
  if (!S.trace || !S.result || REDUCED.matches) {
    S.animating = false;
    S.phase = Infinity;
    paintTrace();
    return;
  }
  S.animating = true;
  S.phase = 0;
  paintTrace();
  pulse(FLOW[0]);
  let p = 0;
  const tick = () => {
    if (token !== S.anim) return;
    p += 1;
    if (p >= FLOW.length) {
      S.animating = false;
      S.phase = Infinity;
      paintTrace();
      return;
    }
    S.phase = p;
    paintTrace();
    pulse(FLOW[p]);
    setTimeout(tick, STEP_MS);
  };
  setTimeout(tick, STEP_MS);
}

// ------------------------------------------------------------------ selection strip (both levels)
function plainTrace(st) {
  const r = S.result;
  if (!r) return null;
  const ex = r.explanation || {};
  const g = ex.attention_branch_gate_mean;
  const pct0 = (x) => fmt.pct(x, 0);
  if (st.tokenIndex != null) {
    const rel = relevanceAt(st.tokenIndex);
    if (rel == null) return null;
    return [h('b', st.short), ` makes up ${pct0(rel)} of the summary`, S.dims.G ? `; an even split would be ${pct0(1 / S.dims.G)}.` : '.'];
  }
  switch (st.key) {
    case 'input': {
      const w = (r.warnings || []).length;
      return w ? `The record passed validation with ${fmt.plural(w, 'warning')}.` : 'The record passed validation with no warnings.';
    }
    case 'tokens':
    case 'cls':
    case 'readout': {
      const top = topGroups(2);
      if (!top.length) return null;
      return ['The summary drew most on ', h('b', top[0].t.short), ` (${pct0(top[0].rel)})`,
        top[1] ? [' and ', h('b', top[1].t.short), ` (${pct0(top[1].rel)})`] : null, '.'];
    }
    case 'block-1-mhsa':
    case 'block-2': {
      const f = clsFocus(st.key === 'block-2' ? 1 : 0);
      if (!f) return null;
      return [`In round ${st.key === 'block-2' ? 2 : 1}, among the groups the summary token looked most at `, h('b', f.token), '.'];
    }
    case 'dense-stem':
    case 'dense-residual':
    case 'dense-projection':
      return Number.isFinite(g) ? ['The dense branch supplies ', h('b', pct0(1 - g)), ' of the final mix.'] : null;
    case 'fusion-gate':
    case 'fused':
      return Number.isFinite(g) ? [h('b.ar-navy', pct0(g)), ' from the attention branch, ', h('b', pct0(1 - g)), ' from the dense branch.'] : null;
    case 'head':
      return ['The highest score goes to ', classBadge(r.prediction), '.'];
    case 'output': {
      const actual = S.input?.actual;
      return ['Prediction ', classBadge(r.prediction), ` with a ${fmt.pct(r.confidence, 1)} chance`,
        r.uncertainty?.low_confidence ? ' (low confidence)' : '',
        actual ? ['; actual outcome ', classBadge(actual)] : null, '.'];
    }
    default:
      return null;
  }
}

function renderStrip() {
  const host = el.strip;
  if (!host) return;
  const st = S.stage.get(S.selected);
  if (!st) {
    mount(host, '');
    return;
  }
  const detail = isDetail();
  const prev = stepFrom(st.key, -1);
  const next = stepFrom(st.key, 1);
  const i = S.order.indexOf(st.key);
  let line = null;
  if (!detail && S.trace && !S.traceError) {
    if (S.result) line = plainTrace(st) || h('span.muted', st.key === 'loss' ? 'Not used when predicting.' : 'The API does not return the values of this block.');
    else line = h('span.muted', 'Sending the student through the network…');
  }
  host.classList.toggle('tracing', !detail && S.trace);
  mount(host,
    h('div.ar-strip-top',
      h('div.ar-strip-name',
        h('span.ar-eyebrow', detail ? `Stage ${i + 1} of ${S.order.length} · ${BRANCH[branchOf(st.key)]}` : BRANCH[branchOf(st.key)]),
        h('h3.ar-stage', detail ? st.name : plainTitle(st))),
      h('div.ar-strip-nav',
        h('button.btn.btn-sm', { type: 'button', disabled: prev === st.key, title: 'Previous block (←)', onclick: () => select(prev) }, icon('back', 15), 'Previous'),
        h('button.btn.btn-sm', { type: 'button', disabled: next === st.key, title: 'Next block (→)', onclick: () => select(next) }, 'Next', icon('arrow', 15)))),
    detail ? h('p.ar-strip-op', st.operation) : h('p.ar-plain', plainLine(st)),
    line ? h('p.ar-strip-trace', h('span.ar-this', 'This student'), h('span', line)) : null);
}

// ------------------------------------------------------------------ detailed inspector
function renderInspector() {
  renderStrip();
  const host = el.inspector;
  if (!host) return;
  const st = S.stage.get(S.selected);
  if (!st || !isDetail()) {
    mount(host, '');
    return;
  }
  const check = paramCheck(st);
  const models = proposedInfo();
  const colA = h('div.ar-col',
    h('div.micro', 'Shape and parameters'),
    h('dl.dl.ar-dl',
      h('dt', 'Output shape'),
      h('dd', st.shape ? h('span.mono', st.shape) : h('span.muted', 'none at inference')),
      h('dt', 'Parameters'),
      h('dd', h('span.mono', fmt.int(st.params)),
        st.params > 0 && S.total ? h('span.muted', ` · ${fmt.pct(st.params / S.total, 1)} of ${fmt.int(models?.params ?? S.total)}`) : null),
      check?.ok ? [h('dt', 'Recount'), h('dd', h('span.mono', `${check.text} = ${fmt.int(check.value)}`), ' ',
        h('span.ar-match', { title: 'The count recomputed from the layer sizes equals the count measured on the checkpoint' }, icon('check', 13), 'matches'))] : null));
  const colB = h('div.ar-col',
    h('div.micro', 'What it does'),
    h('p.ar-explain', explain(st)),
    st.key === 'loss' ? lossTable() : null,
    traceSection(st));
  const colC = h('div.ar-col',
    h('div.micro', 'Where in the code'),
    codeRefs(st),
    h('div.micro.ar-gap', 'Ablation evidence'),
    ablationBlock(st));
  mount(host, colA, colB, colC);
}

function lossTable() {
  const lw = lossWeights();
  if (!lw) return null;
  return h('div.ar-losstab',
    h('table.table.compact',
      h('thead', h('tr', h('th', 'Class'), h('th.r', 'Train n'), h('th.r', 'Weight'))),
      h('tbody', lw.rows.map((r) => h('tr', h('td', classBadge(r.cls)), h('td.r.num', fmt.int(r.n)), h('td.r.num', fmt.num(r.w, 3)))))),
    h('p.small.muted', `Computed here from the train split counts with β = ${lw.beta}${lw.gamma != null ? ` and γ = ${lw.gamma}` : ''}, the configuration selected in validation tuning.`));
}

function fact(label, value, note) {
  return h('div.ar-fact', h('span.ar-fact-k', label), h('span.ar-fact-r', h('span.ar-fact-v', value), note ? h('span.ar-fact-n', note) : null));
}

function relList(limit) {
  const rows = S.tokenizers.map((t, i) => ({ t, rel: relevanceAt(i) })).filter((r) => r.rel != null).sort((a, b) => b.rel - a.rel);
  const mx = rows.length ? rows[0].rel : 1;
  return h('div.ar-rel-list', rows.slice(0, limit || rows.length).map(({ t, rel }) =>
    h('div.ar-rel', h('span.ar-rel-name', t.short), h('span.ar-rel-bar', h('i', { style: { width: `${(rel / mx) * 100}%` } })), h('span.mono', fmt.pct(rel, 1)))));
}

function traceFacts(st) {
  const r = S.result;
  const ex = r.explanation || {};
  const g = ex.attention_branch_gate_mean;
  const out = [];
  if (st.key === 'input') {
    out.push(fact('Input fingerprint', h('span.mono', r.input_fingerprint || '—')));
    out.push(fact('Preprocessing', h('span.mono', fmt.ms(r.latency_breakdown_ms?.preprocessing))));
    out.push(fact('Validation warnings', h('span.mono', String((r.warnings || []).length))));
  } else if (st.tokenIndex != null) {
    const rel = relevanceAt(st.tokenIndex);
    out.push(fact('Rollout share', h('span.mono', fmt.pct(rel, 1)), S.dims.G ? `uniform ${fmt.pct(1 / S.dims.G, 1)}` : null));
    const actual = S.input?.actual;
    const tm = actual ? testMean(actual, st.short) : null;
    if (tm != null) out.push(fact(`Test mean, actual ${actual}`, h('span.mono', fmt.pct(tm, 1))));
    const sh = groupShap(st);
    if (sh) out.push(fact(`SHAP sum, P(${ex.target_class || r.prediction})`, h('span.mono', fmt.signed(sh.sum, 3)), sh.top ? `largest: ${sh.top.label} ${fmt.signed(sh.top.v, 3)}` : null));
  } else if (st.key === 'tokens' || st.key === 'readout') {
    out.push(h('p.small.muted.ar-nomargin', 'Rollout share of each group in the CLS token, largest first:'));
    out.push(relList());
  } else if (st.key === 'block-1-mhsa' || st.key === 'block-2') {
    const layer = st.key === 'block-2' ? 1 : 0;
    const heads = ex.attention_maps?.[layer]?.length || 0;
    out.push(h('p.small.muted.ar-nomargin', 'Where the CLS row of each head puts most weight:'));
    for (let hd = 0; hd < heads; hd++) {
      const sum = headSummary(layer, hd);
      if (sum) out.push(fact(`Head ${hd + 1}`, h('span', h('b', sum.token), ' ', h('span.mono', fmt.pct(sum.weight, 1))), `self ${fmt.pct(sum.self, 1)}`));
    }
  } else if (st.key === 'fusion-gate' || st.key === 'fused') {
    const gv = (ex.gate_values || []).filter(Number.isFinite);
    if (Number.isFinite(g)) out.push(fact('Mean gate', h('span.mono', fmt.num(g, 3)), `${fmt.pct(g, 1)} attention, ${fmt.pct(1 - g, 1)} dense`));
    if (gv.length) {
      out.push(fact('Range', h('span.mono', `${fmt.num(Math.min(...gv), 3)} to ${fmt.num(Math.max(...gv), 3)}`)));
      out.push(fact('Channels above 0.5', h('span.mono', `${gv.filter((v) => v > 0.5).length} of ${gv.length}`)));
    }
    const gm = S.data.benchmarks?.attention?.gate_mean_by_actual_class;
    if (gm) out.push(fact('Test-set means', h('span.mono', S.classes.filter((c) => Number.isFinite(gm[c])).map((c) => `${c.slice(0, 1)} ${fmt.num(gm[c], 3)}`).join(' · ')), 'by actual class'));
  } else if (st.key === 'head' || st.key === 'output') {
    out.push(h('div.ar-probs', S.classes.map((c) => {
      const p = r.probabilities?.[c];
      return h('div.ar-prob', { class: r.prediction === c ? 'pred' : null },
        h('span.badge', { class: `c-${c}` }, c),
        h('span.ar-rel-bar', h('i', { style: { width: `${(p || 0) * 100}%`, background: classColor(c) } })),
        h('span.mono', fmt.pct(p, 1)));
    })));
    const u = r.uncertainty || {};
    if (u.margin != null) out.push(fact('Margin to 2nd', h('span.mono', fmt.num(u.margin, 3)), u.second_choice ? `2nd: ${u.second_choice}` : null));
    if (u.entropy != null) out.push(fact('Entropy', h('span.mono', fmt.num(u.entropy, 3))));
    if (u.threshold != null) out.push(fact('Low confidence', h('span', u.low_confidence ? tag('yes', 'warn') : tag('no', 'outline')), `threshold ${fmt.pct(u.threshold, 0)}`));
  } else if (st.key === 'cls') {
    out.push(h('p.small.muted.ar-nomargin', 'The CLS vector is the same for every student; what changes is what it gathers. See the readout for the groups it drew on.'));
  } else if (st.key === 'loss') {
    out.push(h('p.small.muted.ar-nomargin', 'Not run at inference, so there is nothing to trace.'));
  } else {
    out.push(h('p.small.muted.ar-nomargin', 'POST /predict does not return the activations of this stage.'));
    if (Number.isFinite(g) && st.key.startsWith('dense-')) out.push(fact('Dense share in the fusion', h('span.mono', fmt.pct(1 - g, 1)), '1 − mean gate'));
  }
  return out;
}

function traceSection(st) {
  if (!S.trace) {
    return h('div.ar-trace-hint',
      h('button.btn.btn-sm', { type: 'button', onclick: () => setTrace(true) }, icon('play', 13), 'Trace a real student'),
      h('span.small.muted', 'to see this stage for one student.'));
  }
  if (S.traceError) return h('p.small.muted', 'The trace failed; the message is above the diagram.');
  if (!S.result) return skeleton(64);
  return h('div.ar-trace-facts', h('div.micro', `This student: ${S.input?.label || 'current record'}`), traceFacts(st));
}

function refItem(c) {
  const loc = `${c.file}:${c.line}`;
  return h('li.ar-ref',
    h('div.ar-ref-body',
      h('div.ar-ref-topic', c.topic),
      h('div.ar-ref-line',
        h('code.code-ref', { title: `${c.file}, lines ${c.line} to ${c.end_line}` }, `${c.file}:${c.line}–${c.end_line}`),
        h('span.mono.ar-sym', c.symbol))),
    copyBtn(loc));
}

function codeRefs(st) {
  if (!S.data.audit) {
    if (S.errors.audit) return h('p.small.muted', `Code locations unavailable: ${S.errors.audit.message}`);
    return skeleton(60);
  }
  const map = S.data.audit.code_map || [];
  const refs = (CODE_FOR[codeKey(st.key)] || []).map((sym) => map.find((c) => c.symbol === sym)).filter(Boolean);
  return [
    refs.length ? h('ul.ar-refs', refs.map(refItem)) : h('p.small.muted', 'No code-map entry for this stage.'),
    st.key === 'output' ? h('p.small.muted.ar-note', 'The softmax itself is applied in _NetworkPredictor.forward in src/inference.py; GET /audit does not list that method.') : null,
  ];
}

function ablationBlock(st) {
  if (!S.data.benchmarks?.ablation) return h('p.small.muted', 'Ablation results unavailable.');
  const variant = variantFor(st.key);
  const row = variant ? multiseed(variant) : null;
  if (!row) return h('p.small.muted', 'No ablation variant removes this stage on its own.');
  const meta = (S.data.benchmarks.ablation.variants || []).find((v) => v.variant === variant);
  const verdict = noiseVerdict(row);
  return h('div.ar-abl',
    h('div.ar-abl-head', h('b', meta?.label || variant), verdict.within ? tag('within noise', 'outline') : null),
    meta?.removed ? h('p.small.muted.ar-nomargin', meta.removed) : null,
    h('div.ar-abl-num', h('span.mono', `Δ macro-F1 ${fmt.signed(row.delta_macro_f1_mean, 4)} ± ${fmt.num(row.delta_macro_f1_std, 4)}`),
      h('span.muted', ` over ${row.seeds} seeds; ${row.seeds_below_A_macro_f1} of ${row.seeds} below the full model`)),
    h('p.small.ar-nomargin', verdict.text),
    h('button.btn.btn-sm.ar-abl-link', { type: 'button', onclick: () => S.ctx?.navigate('ablation', { variant }) }, 'Open in 05 Ablation', icon('arrow', 14)));
}

// ------------------------------------------------------------------ Fig. 1 panel
function renderDiagram() {
  const body = el.fig1Body;
  if (!S.stages.length) {
    el.svg = null;
    el.inspector = null;
    el.strip = null;
    el.refs = null;
    el.nodes = new Map();
    el.edges = [];
    if (S.errors.benchmarks) {
      mount(body, h('div.ar-pad', errorAlert(S.errors.benchmarks, { title: 'The architecture table could not be loaded', actions: [retryBtn(['benchmarks'])] })));
    } else {
      mount(body, emptyState('layers', 'No architecture table', 'GET /benchmarks has no architecture_shapes. Run src/export_dashboard.py to rebuild it.'));
    }
    return;
  }
  el.svg = buildDiagram();
  el.strip = h('div.ar-strip', { 'aria-live': 'polite' });
  el.inspector = h('div.ar-inspector.tech', { 'aria-live': 'polite' });
  const d = S.dims;
  const info = proposedInfo();
  const sumNote = info ? (info.params === S.total ? `sum ${fmt.int(S.total)}, equal to the count GET /models reports` : `sum ${fmt.int(S.total)}; GET /models reports ${fmt.int(info.params)}`) : `sum ${fmt.int(S.total)}`;
  mount(body,
    el.strip,
    h('div.ar-svg-wrap', el.svg),
    h('div.ar-fig-cap.tech', caption(1,
      ` SG-FusionNet as served. ${d.G} semantic-group tokens and a CLS token pass through ${d.blocks} pre-LayerNorm Transformer blocks; a residual dense branch reads all ${d.W} columns${d.W > d.N ? ` (${d.N} encoded, ${d.W - d.N} study-progress values)` : ''}; a sigmoid gate mixes the two ${d.D}-d summaries channel by channel. Edge labels are output shapes and grey figures trainable parameters (${sumNote}). With the trace on, token shading is attention-rollout share, the small maps are the attention weights, the gate bar and strip are the fusion gate (navy = attention share), and the ticks beside the bar are test-set means by actual class.`,
      'benchmarks.architecture_shapes (experiments/lab4_architecture_shapes.csv, forward hooks on best_model.pt) · GET /audit · POST /predict when tracing')),
    el.inspector);
  select(S.selected, { sync: false });
  paintTrace();
}

// ------------------------------------------------------------------ Fig. 2: parameter budget
const ATT_TINT = (t) => mix(HEX.card, HEX.accent, t);
const PARTS = [
  { key: 'tok', label: 'Group tokenizers', short: 'Tokenizers', branch: 'att', color: ATT_TINT(0.4), test: (st) => st.tokenIndex != null },
  { key: 'cls', label: 'CLS token', short: 'CLS', branch: 'att', color: ATT_TINT(0.62), test: (st) => st.key === 'cls' },
  { key: 'blocks', label: 'Transformer blocks', short: 'Transformer blocks', branch: 'att', color: HEX.accent, test: (st) => st.key.startsWith('block-') },
  { key: 'readout', label: 'Readout LayerNorm', short: 'Readout', branch: 'att', color: ATT_TINT(0.22), test: (st) => st.key === 'readout' },
  { key: 'dense', label: 'Residual dense branch', short: 'Dense branch', branch: 'dense', color: DENSE, test: (st) => st.key.startsWith('dense-') },
  { key: 'gate', label: 'Fusion gate', short: 'Gate', branch: 'fuse', color: mix(HEX.card, HEX.ink2, 0.55), test: (st) => st.key === 'fusion-gate' },
  { key: 'head', label: 'Classifier head', short: 'Head', branch: 'fuse', color: HEX.ink2, test: (st) => st.key === 'head' },
];
const BRANCH_PARTS = [
  { key: 'att', label: 'Attention branch', short: 'Attention branch', color: HEX.accent },
  { key: 'dense', label: 'Residual dense branch', short: 'Dense branch', color: DENSE },
  { key: 'fuse', label: 'Gate and head', short: 'Gate + head', color: HEX.ink2 },
];

function computeParts(mode) {
  const weighted = S.stages.filter((st) => st.params > 0);
  const comp = PARTS.map((p) => {
    const sts = weighted.filter(p.test);
    return { ...p, stages: sts.map((x) => x.key), names: sts.map((x) => x.name), params: sts.reduce((a, x) => a + x.params, 0) };
  }).filter((p) => p.params > 0);
  const covered = new Set(comp.flatMap((p) => p.stages));
  const rest = weighted.filter((st) => !covered.has(st.key));
  if (rest.length) comp.push({ key: 'other', label: 'Other', short: 'Other', branch: 'other', color: HEX.ink4, stages: rest.map((x) => x.key), names: rest.map((x) => x.name), params: rest.reduce((a, x) => a + x.params, 0) });
  if (mode !== 'branch') return comp;
  return BRANCH_PARTS.map((b) => {
    const ps = comp.filter((p) => p.branch === b.key);
    return { ...b, stages: ps.flatMap((p) => p.stages), names: ps.map((p) => p.label), params: ps.reduce((a, p) => a + p.params, 0) };
  }).filter((p) => p.params > 0).concat(comp.filter((p) => p.branch === 'other'));
}

function partStages(p) {
  if (p.key === 'tok') return `Tokenizer 1–${p.stages.length}`;
  return p.names.join(', ');
}

function linkPart(part, on) {
  el.budgetSvg?.querySelectorAll('[data-part]').forEach((n) => n.classList.toggle('hot', on && n.dataset.part === part?.key));
  el.budgetRows?.forEach((tr, key) => tr.classList.toggle('hot', on && key === part?.key));
  setHover(on && part ? part.stages : null);
}

function budgetSvg(parts) {
  const W = 1100;
  const H = 300;
  const X0 = 196;
  const X1 = 1084;
  const models = (S.data.models?.models || []).slice();
  const proposed = S.data.models?.proposed;
  const metric = S.metric;
  const svg = s('svg', { class: 'ar-svg ar-budget', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Parameter budget of SG-FusionNet by ${S.budgetMode} and the size of all five models` });
  svg.append(
    T(16, 47, 'SG-FusionNet', 't-title t-navy'),
    T(16, 64, S.budgetMode === 'branch' ? `by branch, ${fmt.int(S.total)}` : `by component, ${fmt.int(S.total)}`, 't-dim'));
  let x = X0;
  for (const p of parts) {
    const w = ((X1 - X0) * p.params) / S.total;
    const ink = inkOn(p.color);
    const share = fmt.pct(p.params / S.total, 1);
    const label = w >= 150 ? [T(x + 8, 48, p.label, 'seg-l', { fill: ink }), T(x + 8, 65, `${fmt.int(p.params)} · ${share}`, 't-mono', { fill: ink })]
      : w >= 64 ? [T(x + 6, 48, p.short, 'seg-l', { fill: ink }), T(x + 6, 65, share, 't-mono', { fill: ink })] : null;
    const g = s('g', { class: 'ar-seg', 'data-part': p.key, 'data-tip': `part:${p.key}` },
      s('rect', { x, y: 30, width: Math.max(w, 0.6), height: 44, fill: p.color }), label);
    svg.append(g);
    x += w;
  }

  if (!models.length) {
    svg.append(T(16, 130, S.errors.models ? `GET /models failed: ${S.errors.models.message}` : 'GET /models returned no models.', 't-dim'));
    return svg;
  }
  const value = (m) => (metric === 'bytes' ? m.bytes : m.params);
  const rows = models.filter((m) => Number(value(m)) > 0).sort((a, b) => value(b) - value(a));
  const sg = rows.find((m) => m.key === proposed);
  const max = Math.max(...rows.map(value));
  let ticks;
  let tickLabel;
  let top;
  if (metric === 'bytes') {
    const kb = niceTicks(0, max / 1024, 4);
    top = Math.max(kb[kb.length - 1] * 1024, max);
    ticks = kb.map((t) => t * 1024);
    tickLabel = (t) => (t === 0 ? '0' : `${Math.round(t / 1024)} KB`);
  } else {
    ticks = niceTicks(0, max, 4);
    top = Math.max(ticks[ticks.length - 1], max);
    tickLabel = (t) => (t === 0 ? '0' : `${fmt.int(t / 1000)}k`);
  }
  const sx = linear([0, top], [X0, 900]);
  const y0 = 122;
  const rowH = 30;
  const baseFill = mix(HEX.card, HEX.ink3, 0.32);
  svg.append(T(16, 108, metric === 'bytes' ? 'Checkpoint size on disk, all five served models' : 'Trainable parameters, all five served models', 't-sub'));
  const gridBottom = y0 + rows.length * rowH - 6;
  ticks.forEach((t) => {
    svg.append(s('path', { class: 'ar-grid', d: `M${sx(t)} ${y0 - 6}V${gridBottom}` }), TM(sx(t), gridBottom + 16, tickLabel(t), 't-mono t-dim'));
  });
  rows.forEach((m, i) => {
    const y = y0 + i * rowH;
    const isSg = m.key === proposed;
    const v = value(m);
    const g = s('g', { class: ['ar-mrow', isSg ? 'ours' : null], 'data-tip': `model:${m.key}` },
      T(16, y + 14.5, MODEL_SHORT[m.key] || m.name, isSg ? 't-title t-navy' : 't-name'),
      s('rect', { class: 'ar-mrow-hit', x: 10, y: y - 4, width: 1080, height: rowH - 2 }));
    if (isSg && metric === 'params' && v === S.total) {
      let xx = X0;
      for (const p of parts) {
        const w = sx(p.params) - X0;
        g.append(s('g', { class: 'ar-seg', 'data-part': p.key, 'data-tip': `part:${p.key}` }, s('rect', { x: xx, y, width: Math.max(w, 0.6), height: 20, fill: p.color })));
        xx += w;
      }
    } else {
      g.append(s('rect', { x: X0, y, width: Math.max(1, sx(v) - X0), height: 20, fill: isSg ? HEX.accent : baseFill }));
    }
    const vText = metric === 'bytes' ? fmt.bytes(v) : fmt.int(v);
    g.append(T(sx(v) + 8, y + 14.5, vText, 't-mono t-strong'),
      T(sx(v) + 8 + vText.length * 7.4 + 8, y + 14.5, isSg ? 'reference' : `${ratio(v, value(sg || m))} SG-FusionNet`, 't-dim'));
    svg.append(g);
  });
  return svg;
}

function budgetTip(key) {
  const [kind, a] = key.split(':');
  if (kind === 'part') {
    const p = computeParts(S.budgetMode).find((x) => x.key === a);
    if (!p) return null;
    return h('div', h('b', p.label), h('div.mono', `${fmt.int(p.params)} params · ${fmt.pct(p.params / S.total, 2)}`), h('div', partStages(p)), h('div.ar-tip-hint', 'Click to select in Fig. 1'));
  }
  if (kind === 'model') {
    const m = (S.data.models?.models || []).find((x) => x.key === a);
    const sg = proposedInfo();
    if (!m) return null;
    return h('div',
      h('b', `${m.name} · ${m.lab}`),
      h('div', m.family),
      h('div.mono', `${fmt.int(m.params)} params · ${fmt.bytes(m.bytes)} on disk`),
      sg && m.key !== sg.key ? h('div.mono', `${ratio(m.params, sg.params)} the parameters of SG-FusionNet`) : null);
  }
  return null;
}

function budgetTakeaway(parts) {
  const br = computeParts('branch');
  const get = (k) => br.find((p) => p.key === k)?.params || 0;
  const total = S.total;
  const lines = [];
  lines.push(`The residual dense branch holds ${fmt.pct(get('dense') / total, 1)} of the ${fmt.int(total)} trainable parameters and the attention branch ${fmt.pct(get('att') / total, 1)}; the gate and the head share the remaining ${fmt.pct(get('fuse') / total, 1)}.`);
  const largest = parts.slice().sort((a, b) => b.params - a.params)[0];
  if (largest && S.budgetMode === 'component') lines.push(`The largest single component is the ${largest.label.toLowerCase()} (${fmt.int(largest.params)}).`);
  const models = S.data.models?.models || [];
  const sg = proposedInfo();
  if (sg) {
    const others = models.filter((m) => m.key !== sg.key).sort((a, b) => b.params - a.params);
    if (others.length) {
      lines.push(`Against the Lab 3 baselines: ${others.map((m) => `${MODEL_SHORT[m.key] || m.name} ${ratio(m.params, sg.params)}`).join(', ')} the parameters of SG-FusionNet.`);
    }
  }
  const variantC = variantFor('dense-stem');
  const row = variantC ? multiseed(variantC) : null;
  const ablated = S.data.benchmarks?.ablation?.seed42 || [];
  const single = variantC ? ablated.find((r) => r.variant === variantC) : null;
  if (row && single?.params) {
    const verdict = noiseVerdict(row);
    const extra = ablated[0].params - single.params;
    lines.push(`In the ablation study (Lab 4 training), the network without the dense branch and gate (variant C) has ${fmt.int(single.params)} parameters. Over ${row.seeds} seeds its macro-F1 moved by ${fmt.signed(row.delta_macro_f1_mean, 4)} ± ${fmt.num(row.delta_macro_f1_std, 4)}: ${verdict.within ? `within seed-to-seed noise, so the extra ${fmt.int(extra)} weights show no measurable gain on this test set` : verdict.text.toLowerCase()}.`);
  }
  return h('div.ar-takeaway', h('div.micro', 'Reading the figure'), lines.map((t) => h('p', t)));
}

function renderBudget() {
  const host = el.budgetHost;
  if (!S.stages.length) {
    mount(host, '');
    host.hidden = true;
    return;
  }
  host.hidden = false;
  const parts = computeParts(S.budgetMode);
  el.budgetSvg = budgetSvg(parts);
  el.budgetRows = new Map();
  let tk = null;
  el.budgetSvg.addEventListener('pointermove', (e) => {
    const t = e.target.closest?.('[data-tip]');
    const k = t?.dataset.tip || null;
    if (k !== tk) {
      tk = k;
      const p = k?.startsWith('part:') ? computeParts(S.budgetMode).find((x) => x.key === k.slice(5)) : null;
      linkPart(p, !!p);
      const content = k ? budgetTip(k) : null;
      if (content) tip.show(e, content);
      else tip.hide();
    } else if (k) {
      tip.move(e);
    }
  });
  el.budgetSvg.addEventListener('pointerleave', () => {
    tk = null;
    linkPart(null, false);
    tip.hide();
  });
  el.budgetSvg.addEventListener('click', (e) => {
    const t = e.target.closest?.('[data-part]');
    const p = t ? parts.find((x) => x.key === t.dataset.part) : null;
    if (p) showInDiagram(p.stages);
  });

  const info = proposedInfo();
  const table = h('table.table.compact.ar-ptable',
    h('thead', h('tr', h('th', 'Component'), h('th', 'Stages'), h('th.r', 'Params'), h('th.r', 'Share'))),
    h('tbody', parts.map((p) => {
      const tr = h('tr.clickable', {
        tabindex: '0',
        title: 'Select in Fig. 1',
        onpointerenter: () => linkPart(p, true),
        onpointerleave: () => linkPart(null, false),
        onfocus: () => linkPart(p, true),
        onblur: () => linkPart(null, false),
        onclick: () => showInDiagram(p.stages),
        onkeydown: (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            showInDiagram(p.stages);
          }
        },
      },
      h('td', h('i.ar-sw', { style: { background: p.color } }), p.label),
      h('td.small.muted', partStages(p)),
      h('td.r.num', fmt.int(p.params)),
      h('td.r.num', fmt.pct(p.params / S.total, 1)));
      el.budgetRows.set(p.key, tr);
      return tr;
    })),
    h('tfoot', h('tr',
      h('td', h('b', 'Total')),
      h('td.small', info ? (info.params === S.total ? h('span.ar-match', icon('check', 13), 'equals GET /models') : h('span.ar-mismatch', `GET /models: ${fmt.int(info.params)}`)) : h('span.muted', 'GET /models unavailable')),
      h('td.r.num', h('b', fmt.int(S.total))),
      h('td.r.num', fmt.pct(1, 1)))));

  const modeCtl = segmented([{ value: 'component', label: 'By component' }, { value: 'branch', label: 'By branch' }], S.budgetMode, (v) => {
    S.budgetMode = v;
    renderBudget();
  }, { size: 'sm', label: 'Group the parameters' });
  const metricCtl = segmented([{ value: 'params', label: 'Parameters' }, { value: 'bytes', label: 'File size' }], S.metric, (v) => {
    S.metric = v;
    renderBudget();
  }, { size: 'sm', label: 'Compare models by' });

  mount(host, h('section.panel.flush.ar-fig2',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'Where the parameters are'), h('div.panel-sub', 'Per-stage counts from the traced table, totals of all five models from GET /models')),
      h('div.row', modeCtl, metricCtl)),
    h('div.panel-body',
      h('div.ar-svg-wrap.ar-budget-wrap', el.budgetSvg),
      h('div.ar-budget-foot', h('div', table), budgetTakeaway(parts)),
      h('div.ar-fig-cap', caption(2,
        ` Top: SG-FusionNet's trainable parameters ${S.budgetMode === 'branch' ? 'by branch' : 'by component'} (navy shades: attention branch; warm grey: dense branch; dark grey: gate and head). Bottom: ${S.metric === 'bytes' ? 'checkpoint size on disk' : 'trainable parameters'} of the five served models, SG-FusionNet in navy${S.metric === 'bytes' ? '' : ' and split like the top bar'}. Hover a segment or a row to light up its blocks in Fig. 1; click to select them.`,
        'benchmarks.architecture_shapes · GET /models')))));
}

// ------------------------------------------------------------------ Fig. 3: semantic groups
function paintGroups() {
  for (const [key, card] of el.groupCards) {
    const host = card.querySelector('.ar-gtrace');
    if (!host) continue;
    const st = S.stage.get(key);
    const rel = S.trace && S.result && st ? relevanceAt(st.tokenIndex) : null;
    if (rel == null) {
      mount(host, '');
      host.hidden = true;
      continue;
    }
    host.hidden = false;
    const rels = S.tokenizers.map((_, i) => relevanceAt(i)).filter((v) => v != null);
    const mx = Math.max(...rels, 1e-9);
    const sh = groupShap(st);
    mount(host,
      h('div.ar-gtrace-row', h('span.muted', 'Rollout'), h('span.ar-rel-bar', h('i', { style: { width: `${(rel / mx) * 100}%` } })), h('b.mono', fmt.pct(rel, 1))),
      sh ? h('div.ar-gtrace-row', h('span.muted', `SHAP, P(${S.result.prediction})`), h('span.mono', { class: sh.sum > 0 ? 'ar-pos' : 'ar-neg' }, fmt.signed(sh.sum, 3))) : null);
  }
}

function renderGroups() {
  const host = el.groupsHost;
  const schema = S.data.schema;
  el.groupCards = new Map();
  if (!schema?.groups?.length) {
    mount(host, h('section.panel', h('div.panel-body',
      S.errors.schema ? errorAlert(S.errors.schema, { title: 'The feature groups could not be loaded', actions: [retryBtn(['schema'])] })
        : emptyState('grid', 'No groups in the schema', 'GET /schema returned no feature groups.'))));
    return;
  }
  const cards = schema.groups.map((g, i) => {
    const tk = S.tokenizers.find((t) => t.groupName === g.group) || S.tokenizers[i] || null;
    const card = h('div.ar-group', {
      onpointerenter: () => tk && setHover([tk.key, 'input']),
      onpointerleave: () => setHover(null),
    },
    h('button.ar-group-btn', {
      type: 'button',
      'aria-pressed': String(!!tk && S.selected === tk.key),
      title: tk ? `Select tokenizer ${tk.tokenIndex + 1} in Fig. 1` : null,
      onclick: () => tk && showInDiagram([tk.key]),
    },
    h('span.ar-gi.mono', String(i + 1)), h('b', g.short), h('span.ar-gname', g.group)),
    h('div.ar-gmeta.mono', tk?.io
      ? `${fmt.plural(g.fields.length, 'field')} → ${tk.io[0]} cols → ${fmt.int(tk.params)} params`
      : fmt.plural(g.fields.length, 'field')),
    h('ul.ar-fields', g.fields.map((f) => h('li', { title: f.help || null }, h('span', f.label), f.kind === 'nominal' ? h('span.ar-kind', 'one-hot') : null))),
    h('div.ar-gtrace', { hidden: true }));
    if (tk) {
      el.groupCards.set(tk.key, card);
      card.classList.toggle('sel', S.selected === tk.key);
    }
    return card;
  });
  const nominal = schema.groups.flatMap((g) => g.fields).filter((f) => f.kind === 'nominal').length;
  const widest = S.tokenizers.filter((t) => t.io).sort((a, b) => b.io[0] - a.io[0])[0];
  const widestNominal = widest?.group?.fields?.filter((f) => f.kind === 'nominal').length || 0;
  const widestNote = widest && widestNominal
    ? ` ${widest.short} has only ${fmt.plural(widest.group.fields.length, 'field')}, but ${widestNominal} of them are categorical, so it needs the most columns (${widest.io[0]}) and the most tokenizer parameters (${fmt.int(widest.params)}).`
    : '';
  mount(host, h('section.panel.flush.ar-fig3',
    h('header.panel-head',
      h('div', h('h3.panel-title', `The ${schema.groups.length} semantic groups`), h('div.panel-sub', 'One token per group; fields and labels from GET /schema'))),
    h('div.panel-body',
      h('div.ar-groups', cards),
      h('div.ar-fig-cap', caption(3,
        ` The ${schema.raw_features?.length ?? ''} raw fields in their ${schema.groups.length} groups. ${nominal} categorical fields (marked one-hot) are one-hot encoded with rare codes merged, the rest are standardised.${widestNote} Columns and parameters per group come from the traced table. With the trace on, each card adds the group's rollout share and its summed SHAP value for the predicted class.`,
        'GET /schema · benchmarks.architecture_shapes · POST /predict when tracing')))));
  paintGroups();
}

// ------------------------------------------------------------------ audit
const tick = (ok) => (ok
  ? h('span.ar-tick.ok', icon('check', 15), h('span.sr-only', 'yes'))
  : h('span.ar-tick.bad', icon('x', 15), h('span.sr-only', 'no')));

function shaButton(sha) {
  const b = h('button.ar-sha.mono', {
    type: 'button',
    'aria-label': `Copy SHA-256 ${sha}`,
    onclick: async () => {
      const ok = await copyText(sha);
      toast(ok ? 'SHA-256 copied' : 'Copy failed: the browser blocked the clipboard.', ok ? 'ok' : 'error', 1600);
    },
  }, fmt.sha(sha, 12));
  b.addEventListener('pointerenter', (e) => tip.show(e, h('div', h('b', 'SHA-256'), h('div.mono.ar-hash', sha), h('div.ar-tip-hint', 'Click to copy'))));
  b.addEventListener('pointermove', (e) => tip.move(e));
  b.addEventListener('pointerleave', () => tip.hide());
  return b;
}

// The four start-up facts, shared by the simple summary and the detailed panel.
function auditFacts() {
  const audit = S.data.audit;
  const health = S.data.health;
  const files = audit.files || [];
  const forbidden = audit.forbidden_modules_imported || [];
  const hForbidden = health?.forbidden_modules_imported;
  const verified = files.filter((f) => f.verified === true).length;
  const parityRows = files.filter((f) => typeof f.preprocessing_parity === 'boolean');
  const parityOk = parityRows.filter((f) => f.preprocessing_parity).length;
  return {
    files, forbidden, verified, parityRows, parityOk,
    noTraining: forbidden.length === 0 && (!hForbidden || hForbidden.length === 0),
    once: audit.load_count === 1,
    hashes: files.length > 0 && verified === files.length && health?.checksums_verified !== false,
    parity: parityRows.length > 0 && parityOk === parityRows.length,
  };
}

function auditSummary() {
  const host = el.auditSimple;
  if (!host) return;
  if (!S.data.audit) {
    mount(host, S.errors.audit ? h('p.small.muted', `The audit could not be loaded: ${S.errors.audit.message}`) : skeleton(36));
    return;
  }
  const f = auditFacts();
  const items = [
    [f.hashes, 'Saved weights match their recorded fingerprints'],
    [f.parity, 'Same data preparation as in training'],
    [f.noTraining, 'No training code inside the server'],
    [f.once, 'Weights loaded once, at start-up'],
  ];
  mount(host,
    h('ul.ar-pills', items.map(([ok, text]) => h('li.ar-pill', { class: ok ? 'ok' : 'bad' }, icon(ok ? 'check' : 'x', 15), h('span', text), h('span.sr-only', ok ? '(passed)' : '(failed)')))),
    h('p.ar-audit-hint', 'The expert view (', h('kbd', 'D'), ') adds the code map with every file and line, and the weight hashes.'));
}

function checksPanel() {
  const audit = S.data.audit;
  const health = S.data.health;
  const models = S.data.models;
  const f = auditFacts();
  const pre = models?.shared_artifacts?.['preprocessor.pkl'] || f.files.find((x) => /preprocessor\.pkl$/.test(x.path));
  const loadedAt = models?.loaded_once_at || health?.loaded_at;
  const served = health?.requests ? Object.values(health.requests).reduce((a, b) => a + (Number(b) || 0), 0) : null;
  const items = [
    {
      ok: f.noTraining,
      title: 'No training code in the server',
      value: `forbidden_modules_imported = ${JSON.stringify(f.forbidden)}`,
      text: f.forbidden.length === 0
        ? 'The server checks sys.modules against a fixed list of training, tuning, ablation, loss, dataset and evaluation modules (FORBIDDEN_MODULES in src/inference.py). None of them is loaded.'
        : `These training modules are loaded in the running server: ${f.forbidden.join(', ')}.`,
      src: health ? 'GET /audit · GET /health agree' : 'GET /audit',
    },
    {
      ok: f.once,
      title: 'Weights loaded once',
      value: `load_count = ${audit.load_count}`,
      text: `All ${models?.models?.length ?? ''} networks were loaded at start-up${loadedAt ? ` (${fmt.time(loadedAt)})` : ''}${health?.registry_load_ms != null ? ` in ${fmt.ms(health.registry_load_ms)}` : ''}. Every request since${served != null ? `, ${fmt.int(served)} so far,` : ''} reuses them.`,
      src: 'GET /audit · GET /models loaded_once_at',
    },
    {
      ok: f.hashes,
      title: 'Checksums verified',
      value: `${f.verified} / ${f.files.length} files`,
      text: 'At start-up every checkpoint and preprocessor file is hashed and compared with weights_manifest.json. On a mismatch no model is loaded and prediction requests are refused (HTTP 503, models_unavailable) instead of running on unverified weights.',
      src: 'GET /audit files[].verified',
    },
    {
      ok: f.parity,
      title: 'Same preprocessor as in training',
      value: `${f.parityOk} / ${f.parityRows.length} networks`,
      text: `Each checkpoint stores the SHA-256 of the preprocessor it was trained with, and it equals the served preprocessor.pkl${pre?.sha256 ? ` (${fmt.sha(pre.sha256, 12)})` : ''}.`,
      src: 'GET /audit files[].preprocessing_parity',
    },
  ];
  const versions = health?.versions ? Object.entries(health.versions).map(([k, v]) => `${k.replace('_', '-')} ${v}`).join(' · ') : null;
  return h('section.panel.ar-checks-panel',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'Decoupling and start-up checks'), h('div.panel-sub', 'What the running server reports about itself')),
      h('div.row',
        S.checkedAt ? h('span.small.muted', `checked ${fmt.time(S.checkedAt)}`) : null,
        h('button.btn.btn-sm', {
          type: 'button',
          title: 'Call GET /audit and GET /health again',
          onclick: async (e) => {
            e.currentTarget.disabled = true;
            await loadAll(['audit', 'health'], { force: true });
            renderAudit();
            renderInspector();
            if (S.data.audit) toast('Audit re-checked', 'ok', 1600);
          },
        }, icon('refresh', 15), 'Re-check now'))),
    h('div.panel-body',
      h('div.ar-checks', items.map((it) => h('div.ar-check', { class: it.ok ? 'ok' : 'bad' },
        h('div.ar-check-head', icon(it.ok ? 'ok' : 'error', 18), h('b', it.title)),
        h('div.ar-check-val.mono', it.value),
        h('p', it.text),
        h('div.ar-check-src', it.src)))),
      !health && S.errors.health ? h('p.small.muted', `GET /health failed (${S.errors.health.message}); the checks above use GET /audit only.`) : null),
    versions ? h('footer.panel-foot', h('span', 'Serving stack:'), h('span.mono', versions)) : null);
}

function codeMapPanel() {
  const codeMap = S.data.audit.code_map || [];
  const areas = [...new Set(codeMap.map((c) => c.area))];
  if (S.area !== 'All' && !areas.includes(S.area)) S.area = 'All';
  const body = h('tbody');
  const countEl = h('span.small.muted');
  const chips = h('div.ar-chips', { role: 'group', 'aria-label': 'Filter the code map by area' },
    ['All', ...areas].map((a) => h('button.chip', {
      type: 'button',
      'aria-pressed': String(S.area === a),
      dataset: { area: a },
      onclick: () => setArea(a),
    }, a, h('span.ar-chip-n.mono', String(a === 'All' ? codeMap.length : codeMap.filter((c) => c.area === a).length)))));
  const search = h('input.input.ar-search', {
    type: 'search',
    value: S.query,
    placeholder: 'Topic, symbol or file',
    'aria-label': 'Search the code map',
    oninput: debounce(() => {
      S.query = search.value;
      draw();
    }, 120),
  });
  const visible = () => {
    const q = S.query.trim().toLowerCase();
    return codeMap.filter((c) => (S.area === 'All' || c.area === S.area)
      && (!q || `${c.topic} ${c.symbol} ${c.file} ${c.area}`.toLowerCase().includes(q)));
  };
  function draw() {
    const rows = visible();
    const groups = [...new Set(rows.map((c) => c.area))];
    mount(body, rows.length ? groups.map((area) => [
      h('tr.ar-area-row', h('td', { colspan: '5' }, h('b', area), h('span.muted', ` · ${rows.filter((c) => c.area === area).length}`))),
      rows.filter((c) => c.area === area).map((c) => {
        const keys = stagesForSymbol(c.symbol);
        return h('tr', {
          onpointerenter: keys.length ? () => setHover(keys) : null,
          onpointerleave: keys.length ? () => setHover(null) : null,
        },
        h('td', c.topic),
        h('td.mono.small', c.symbol),
        h('td', h('div.ar-loc', h('code.code-ref', { title: `${c.file}, lines ${c.line} to ${c.end_line}` }, `${c.file}:${c.line}–${c.end_line}`), copyBtn(`${c.file}:${c.line}`))),
        h('td.r.num', c.line != null && c.end_line != null ? String(c.end_line - c.line + 1) : '—'),
        h('td', keys.length ? h('button.btn.btn-quiet.btn-sm', { type: 'button', title: `Select ${S.stage.get(keys[0])?.name} in Fig. 1`, onclick: () => showInDiagram(keys) }, icon('eye', 14), 'Show') : h('span.muted.small', '—')));
      }),
    ]) : h('tr', h('td', { colspan: '5' }, h('span.muted', 'No code-map entry matches this filter.'))));
    countEl.textContent = `${rows.length} of ${codeMap.length} shown`;
    chips.querySelectorAll('.chip').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.area === S.area)));
  }
  el.drawCodeMap = draw;
  const asText = () => visible().map((c) => `${c.area}\t${c.topic}\t${c.file}:${c.line}-${c.end_line}\t${c.symbol}`).join('\n');
  draw();
  return h('section.panel.flush.ar-codemap',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'Code map'), h('div.panel-sub', 'Where each part lives; line numbers parsed from the source on every call')),
      h('div.row',
        h('button.btn.btn-sm', {
          type: 'button',
          onclick: async () => {
            const ok = await copyText(asText());
            toast(ok ? 'Code map copied as text' : 'Copy failed: the browser blocked the clipboard.', ok ? 'ok' : 'error', 1800);
          },
        }, icon('copy', 15), 'Copy'),
        h('button.btn.btn-sm', {
          type: 'button',
          onclick: () => download('eduguard_code_map.csv', toCsv(visible(), ['area', 'topic', 'symbol', 'file', 'line', 'end_line']), 'text/csv'),
        }, icon('download', 15), 'CSV'))),
    h('div.ar-codemap-tools', chips, h('div.row', search, countEl)),
    h('div.table-wrap', h('table.table.compact.ar-codemap-table',
      h('thead', h('tr', h('th', 'Topic'), h('th', 'Symbol'), h('th', 'Location'), h('th.r', 'Lines'), h('th', 'Fig. 1'))),
      body)),
    h('div.ar-fig-cap', caption(null, [h('span.fig', 'Table 1'), ' Code map of the served system. Copy puts file:line on the clipboard (paste it into the editor’s Go to File); Show selects the block in Fig. 1.'], 'GET /audit code_map (parsed with ast when the request arrives)')));
}

function setArea(area) {
  S.area = area;
  el.drawCodeMap?.();
  syncUrl();
}

function filesPanel() {
  const audit = S.data.audit;
  const models = S.data.models;
  const proposed = models?.proposed;
  const rows = (audit.files || []).map((f) => {
    const file = f.path.split('/').pop();
    const model = models?.models?.find((m) => m.weights === f.path) || null;
    const shared = models?.shared_artifacts?.[file] || null;
    return {
      file,
      dir: f.path.slice(0, f.path.length - file.length),
      owner: model ? (MODEL_SHORT[model.key] || model.name) : 'Shared by all models',
      ownerKey: model?.key || null,
      bytes: model?.bytes ?? shared?.bytes ?? null,
      sha: f.sha256,
      verified: f.verified === true,
      parity: typeof f.preprocessing_parity === 'boolean' ? f.preprocessing_parity : null,
    };
  });
  const table = sortableTable({
    columns: [
      { key: 'file', label: 'File', render: (r) => h('div.ar-file', h('span.mono', r.file), h('span.ar-file-dir.mono', r.dir)) },
      { key: 'owner', label: 'Used by', render: (r) => h('span.ar-owner', { class: r.ownerKey && r.ownerKey === proposed ? 'ours' : null }, r.owner) },
      { key: 'bytes', label: 'Size', align: 'r', format: (v) => fmt.bytes(v), sortValue: (r) => r.bytes ?? -1 },
      { key: 'sha', label: 'SHA-256', sort: false, render: (r) => shaButton(r.sha) },
      { key: 'verified', label: 'Manifest', align: 'c', sortValue: (r) => (r.verified ? 1 : 0), render: (r) => tick(r.verified), title: 'SHA-256 equals weights_manifest.json' },
      { key: 'parity', label: 'Parity', align: 'c', sortValue: (r) => (r.parity == null ? -1 : r.parity ? 1 : 0), render: (r) => (r.parity == null ? h('span.muted.small', 'n/a') : tick(r.parity)), title: 'Trained with the served preprocessor' },
    ],
    rows,
    rowClass: (r) => (r.ownerKey && r.ownerKey === proposed ? 'ours' : null),
    compact: true,
  });
  return h('section.panel.flush.ar-files',
    h('header.panel-head',
      h('div', h('h3.panel-title', 'Weight and preprocessor files'), h('div.panel-sub', 'Hover a hash for all 64 hex digits; click to copy. Click a column to sort.'))),
    table,
    h('div.ar-fig-cap', caption(null, [h('span.fig', 'Table 2'), ` ${rows.filter((r) => r.verified).length} of ${rows.length} files match weights_manifest.json; parity applies to the networks only (n/a for the shared files).`], 'GET /audit files · GET /models bytes')));
}

function renderAudit() {
  const host = el.auditHost;
  const audit = S.data.audit;
  el.drawCodeMap = null;
  auditSummary();
  if (!audit) {
    mount(el.auditLede, 'The audit lists where each part of the system lives in the code and checks the files the server loaded.');
    mount(host, S.errors.audit
      ? errorAlert(S.errors.audit, { title: 'The audit could not be loaded', actions: [retryBtn(['audit', 'health'])] })
      : skeleton(200));
    return;
  }
  const f = auditFacts();
  const codeMap = audit.code_map || [];
  const areas = new Set(codeMap.map((c) => c.area)).size;
  const loadedAt = S.data.models?.loaded_once_at || S.data.health?.loaded_at;
  mount(el.auditLede,
    `The line numbers below are read from the source files with Python's ast module each time /audit answers, so they follow the code on disk. ${f.verified} of ${f.files.length} files match the SHA-256 in the manifest, ${f.parityOk} of ${f.parityRows.length} networks were trained with the served preprocessor, and the running server has ${f.forbidden.length ? `imported ${f.forbidden.length} training modules` : 'imported no training module'}.`);
  mount(host,
    h('div.kpis.ar-kpis',
      kpi('Code locations', String(codeMap.length), `${areas} areas, parsed live`),
      kpi('SHA-256 verified', h('span', String(f.verified), h('small', `/ ${f.files.length}`)), 'against weights_manifest.json', { cls: f.verified === f.files.length ? 'ar-kpi-ok' : 'ar-kpi-bad' }),
      kpi('Preprocessing parity', h('span', String(f.parityOk), h('small', `/ ${f.parityRows.length}`)), 'networks trained with it', { cls: f.parityOk === f.parityRows.length ? 'ar-kpi-ok' : 'ar-kpi-bad' }),
      kpi('Training modules imported', String(f.forbidden.length), 'forbidden_modules_imported', { cls: f.forbidden.length === 0 ? 'ar-kpi-ok' : 'ar-kpi-bad' }),
      kpi('Weight loads', String(audit.load_count ?? '—'), loadedAt ? `since start-up at ${fmt.time(loadedAt)}` : 'since start-up', { cls: audit.load_count === 1 ? 'ar-kpi-ok' : 'ar-kpi-bad' })),
    checksPanel(),
    codeMapPanel(),
    filesPanel());
}

// ------------------------------------------------------------------ URL and lifecycle
function resolveStage(raw) {
  if (!raw) return null;
  const q = slug(raw);
  if (!q) return null;
  if (S.stage.has(q)) return q;
  const alias = {
    gate: 'fusion-gate', fusion: 'fusion-gate', fuse: 'fusion-gate', mhsa: 'block-1-mhsa', att: 'block-1-mhsa', attention: 'block-1-mhsa',
    'block-1': 'block-1-mhsa', block1: 'block-1-mhsa', ffn: 'block-1-ffn', block2: 'block-2', dense: 'dense-stem',
    tokenizer: 'tokenizer-1', tokenizers: 'tokenizer-1', softmax: 'output', 'training-loss': 'loss', focal: 'loss',
    'cb-focal-loss': 'loss', mix: 'fused', summary: 'readout', record: 'input',
  }[q];
  if (alias && S.stage.has(alias)) return alias;
  const tk = S.tokenizers.find((t) => slug(t.short) === q || slug(t.groupName) === q);
  if (tk) return tk.key;
  return S.order.find((k) => k.startsWith(q)) || null;
}

function syncUrl() {
  if (!S.ctx?.isActive()) return;
  const p = new URLSearchParams();
  if (S.selected && S.selected !== DEFAULT_STAGE) p.set('block', S.selected);
  if (S.trace) p.set('trace', '1');
  if (S.area !== 'All') p.set('area', S.area);
  const query = p.toString();
  const target = `#/architecture${query ? `?${query}` : ''}`;
  if (location.hash !== target) {
    try {
      history.replaceState(null, '', target);
    } catch { /* ignore */ }
  }
}

function diagramInView() {
  const r = el.diagramPanel?.getBoundingClientRect();
  return !!r && r.bottom > 120 && r.top < innerHeight - 120;
}

function onKey(evt) {
  if (!S.ready || !S.ctx?.isActive()) return;
  if (evt.defaultPrevented || typingTarget(evt) || evt.ctrlKey || evt.metaKey || evt.altKey) return;
  if (evt.key === 't' || evt.key === 'T') {
    evt.preventDefault();
    setTrace(!S.trace);
    return;
  }
  if ((evt.key === 'ArrowLeft' || evt.key === 'ArrowRight') && S.stages.length) {
    if (evt.target instanceof Element && evt.target.closest('.seg, .tabs, .ar-chips, .shortcut-sheet')) return;
    if (!diagramInView()) return;
    evt.preventDefault();
    const next = stepFrom(S.selected, evt.key === 'ArrowRight' ? 1 : -1);
    if (next !== S.selected) select(next);
  }
}

function onDetail() {
  if (!S.ready) return;
  tip.hide();
  tipKey = null;
  S.hoverKey = null;
  renderDiagram();
  renderTraceBar();
}

function renderAll() {
  buildModel();
  renderDiagram();
  renderBudget();
  renderGroups();
  renderAudit();
  renderTraceControls();
  renderTraceBar();
}

export default {
  async mount(root, ctx) {
    S.ctx = ctx;
    el.root = root;
    el.traceSwitch = switchCtl('Trace a real student', false, (on) => setTrace(on), { title: 'Send one held-out student through the network and animate the values (T)' });
    el.selectHost = h('span.ar-select-host');
    el.traceBar = h('div.ar-trace-bar', { 'aria-live': 'polite' });
    el.fig1Body = h('div.panel-body', h('div.ar-pad', skeleton(440)));
    el.diagramPanel = h('section.panel.flush.ar-fig1',
      h('header.panel-head',
        h('div',
          h('h3.panel-title', 'SG-FusionNet', h('span.tech', ', tensor by tensor'), h('span.simple-only', ', block by block')),
          h('div.panel-sub',
            h('span.simple-only', 'Hover or click a block, or step with ', h('kbd', '←'), ' ', h('kbd', '→'), '.'),
            h('span.tech', 'Every block is a button: hover to light its path, click for its code and parameters, ← → to step'))),
        h('div.row.ar-trace-ctl', el.traceSwitch, h('kbd.ar-kbd', { title: 'Keyboard shortcut' }, 'T'), el.selectHost)),
      el.traceBar,
      el.fig1Body);
    el.budgetHost = h('div.ar-section.tech', skeleton(300));
    el.groupsHost = h('div.ar-section.tech', skeleton(240));
    el.auditSimple = h('div.ar-audit-simple.simple-only');
    el.auditLede = h('p.section-lede.tech', '');
    el.auditHost = h('div.stack.ar-audit.tech', skeleton(92), skeleton(200), skeleton(320));
    mount(root,
      pageHead({
        title: 'Architecture & audit',
        lede: [
          h('span.simple-only', 'How SG-FusionNet turns one student’s record into a prediction. Click any block to see what it does.'),
          h('span.tech', 'SG-FusionNet as the server runs it, drawn from the stage shapes recorded on the saved checkpoint. Click a block for its operation, parameters and exact code location, or trace one real student through the network. The audit below checks that the server uses the saved weights, the training preprocessor and no training code.'),
        ],
        actions: [h('span.small.muted.tech', h('kbd', 'T'), ' trace · ', h('kbd', '←'), ' ', h('kbd', '→'), ' step through blocks · ', h('kbd', 'D'), ' easy view')],
      }),
      el.diagramPanel,
      el.budgetHost,
      el.groupsHost,
      el.auditTitle = h('h2.section.ar-audit-title', 'Code and weight audit'),
      el.auditSimple,
      el.auditLede,
      el.auditHost);
    pageTabs(root, [
      { id: 'diagram', label: 'The network', from: el.diagramPanel },
      { id: 'parameters', label: 'Where the parameters are', from: el.budgetHost },
      { id: 'groups', label: 'The 8 groups', from: el.groupsHost },
      { id: 'audit', label: 'Code and weight audit', from: el.auditTitle },
    ], { key: 'architecture' });
    renderTraceBar();
    await loadAll();
    renderAll();
    store.on('record', onRecord);
    document.addEventListener('keydown', onKey);
    window.addEventListener('detailchange', onDetail);
    S.ready = true;
    root.dataset.ready = 'true';
  },

  show(params) {
    if (!S.ready) return;
    const p = params || new URLSearchParams();
    const block = resolveStage(p.get('block'));
    if (block) select(block, { sync: false });
    const area = p.get('area');
    if (area && S.data.audit) {
      const match = [...new Set((S.data.audit.code_map || []).map((c) => c.area))].find((a) => slug(a) === slug(area));
      if (match) {
        setArea(match);
        reveal(el.auditHost);
      }
    }
    const trace = p.get('trace');
    if (trace === '1' && !S.trace) setTrace(true, { sync: false });
    else if (trace === '0' && S.trace) setTrace(false, { sync: false });
    else if (S.trace && S.stale) {
      S.stale = false;
      runTrace();
    }
    S.stale = false;
    syncUrl();
  },

  hide() {
    tip.hide();
    tipKey = null;
    S.hoverKey = null;
    setHover(null);
  },
};
