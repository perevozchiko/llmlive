// LLM Live: the models run here, off the main thread.
// The worker generates ahead of the animation and posts one message per chosen token.
// The 135M model runs on Transformers.js; the tiny ones run on our C++ engine (tiny.wasm).

import { TinyModel } from './tiny.js?v=10';

const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
const SMOL = 'HuggingFaceTB/SmolLM2-135M-Instruct';
const SMOL_REV = '12fd25f77366fa6b3b4b768ec3050bf629380bac';
const TINY = 'https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/';
const TINY_FILES = {
  t260k: { model: TINY + 'stories260K/stories260K.bin', tok: TINY + 'stories260K/tok512.bin' },
  t15m: { model: TINY + 'stories15M.bin', tok: new URL('./models/tokenizer-32k.bin', import.meta.url).href },
};
const WASM = new URL('./tiny.wasm?v=10', import.meta.url).href;
const POOL = 64;   // candidates kept per step (sorted by score)
const SHOW = 8;    // candidates sent to the page
const END_IDS = { smol: new Set([0, 2]), t260k: new Set([1, 2]), t15m: new Set([1, 2]) };

let T;
const M = {};       // loaded models by id: { kind, textOf, ... }
const loading = {}; // promises of models being loaded
let runId = 0;      // bumps on every new run; older runs stop at their next step
let chain = Promise.resolve(); // runs never overlap

const post = (m) => self.postMessage(m);

// Small seeded PRNG so a run is repeatable: same seed + step gives the same draw.
function rand(seed, step) {
  let t = (seed ^ Math.imul(step + 1, 0x9e3779b1)) >>> 0;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

// Index of the POOL highest scores, best first, without sorting all 49k entries.
function topIndices(L) {
  const idx = new Int32Array(POOL).fill(-1);
  const val = new Float32Array(POOL).fill(-Infinity);
  for (let i = 0; i < L.length; i++) {
    const v = L[i];
    if (v <= val[POOL - 1]) continue;
    let j = POOL - 1;
    while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
    val[j] = v; idx[j] = i;
  }
  return idx;
}

// Turns raw scores into what the page shows and picks the next token.
function decide(L, s, step, forced, tokText) {
  const temp = s.temp;
  const greedy = temp < 0.05;
  const tt = greedy ? 1 : temp;
  let max = -Infinity;
  for (let i = 0; i < L.length; i++) if (L[i] > max) max = L[i];
  let sum = 0;
  for (let i = 0; i < L.length; i++) sum += Math.exp((L[i] - max) / tt);
  const top = topIndices(L);
  const prob = (id) => Math.exp((L[id] - max) / tt) / sum;

  // Which candidates survive top-k and top-p.
  const k = greedy ? 1 : Math.max(1, Math.min(s.topk, POOL));
  const kept = [];
  let cum = 0;
  for (let r = 0; r < POOL && kept.length < k; r++) {
    const id = top[r];
    if (id < 0) break;
    kept.push(id);
    cum += prob(id);
    if (!greedy && cum >= s.topp) break;
  }
  const keptMass = kept.reduce((a, id) => a + prob(id), 0);

  let chosen, draw = null;
  if (forced != null) {
    chosen = forced;
  } else if (greedy) {
    chosen = kept[0];
  } else {
    draw = rand(s.seed, step);
    let acc = 0;
    chosen = kept[kept.length - 1];
    for (const id of kept) {
      acc += prob(id) / keptMass;
      if (draw < acc) { chosen = id; break; }
    }
  }

  const keptSet = new Set(kept);
  const cands = [];
  for (let r = 0; r < POOL && cands.length < SHOW; r++) {
    const id = top[r];
    if (id < 0) break;
    cands.push({ id, t: tokText(id), p: prob(id), k: keptSet.has(id) ? 1 : 0 });
  }
  if (!cands.some((c) => c.id === chosen)) {
    cands.push({ id: chosen, t: tokText(chosen), p: prob(chosen), k: keptSet.has(chosen) ? 1 : 0 });
  }
  return { id: chosen, t: tokText(chosen), p: prob(chosen), draw, forced: forced != null, cands, keptMass, nKept: kept.length };
}

async function loadSmol(progress) {
  post({ type: 'status', model: 'smol', text: 'Loading the runtime…' });
  T = await import(LIB);
  T.env.allowLocalModels = false;
  T.env.useBrowserCache = true;
  const tokenizer = await T.AutoTokenizer.from_pretrained(SMOL, { revision: SMOL_REV, progress_callback: progress });
  const model = await T.AutoModelForCausalLM.from_pretrained(SMOL, {
    revision: SMOL_REV, dtype: 'q8', device: 'wasm', progress_callback: progress,
  });
  post({ type: 'status', model: 'smol', text: 'Warming up…' });
  await model.generate({ ...tokenizer('Hi'), max_new_tokens: 1, do_sample: false });
  const cache = new Map();
  const textOf = (id) => {
    let t = cache.get(id);
    if (t === undefined) { t = tokenizer.decode([id], { skip_special_tokens: false }); cache.set(id, t); }
    return t;
  };
  return { kind: 'tjs', tokenizer, model, textOf, vocab: model.config?.vocab_size || 49152 };
}

async function loadTiny(id, onBytes) {
  const f = TINY_FILES[id];
  const m = await TinyModel.load({ wasmUrl: WASM, modelUrl: f.model, tokUrl: f.tok, onProgress: onBytes });
  return { kind: 'tiny', m, textOf: (i) => m.tok.piece(i), vocab: m.cfg.vocab, seqLen: m.cfg.seqLen };
}

function load(id) {
  if (M[id]) { post({ type: 'ready', model: id, vocab: M[id].vocab }); return Promise.resolve(); }
  if (loading[id]) return loading[id];
  const files = {};
  const sendProgress = () => {
    let loaded = 0, total = 0;
    for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
    post({ type: 'progress', model: id, loaded, total });
  };
  const tjsProgress = (e) => {
    if (e.status === 'progress' && e.file) { files[e.file] = { loaded: e.loaded || 0, total: e.total || 0 }; sendProgress(); }
  };
  const bytes = (loaded, total) => { files.all = { loaded, total }; sendProgress(); };
  loading[id] = (id === 'smol' ? loadSmol(tjsProgress) : loadTiny(id, bytes))
    .then((x) => { M[id] = x; post({ type: 'ready', model: id, vocab: x.vocab }); })
    .catch((err) => { post({ type: 'error', model: id, loadFailed: true, text: String(err?.message || err) }); })
    .finally(() => { delete loading[id]; });
  return loading[id];
}

function promptIds(x, mode, text) {
  if (x.kind === 'tiny') return x.m.tok.encode(text, true);
  if (mode === 'ask') {
    const rendered = x.tokenizer.apply_chat_template([{ role: 'user', content: text }], {
      add_generation_prompt: true, tokenize: false,
    });
    return x.tokenizer.encode(rendered, { add_special_tokens: false });
  }
  return x.tokenizer.encode(text, { add_special_tokens: false });
}

const yieldNow = () => new Promise((r) => setTimeout(r, 0));

// Tiny models: a plain loop over our engine, so it can be stopped between any two tokens.
async function runTiny(x, msg, my, pIds) {
  const { prefix = [], forced = [], settings, stopAfterForced = false, startStep = 0 } = msg;
  const ids = pIds.concat(prefix);
  const room = x.seqLen - ids.length;
  const limit = Math.min(stopAfterForced ? forced.length : msg.maxNew ?? 120, room);
  if (limit <= 0) { post({ type: 'done', tag: msg.tag, reason: 'length' }); return; }
  let L;
  for (let pos = 0; pos < ids.length; pos++) L = x.m.forward(ids[pos], pos);
  let pos = ids.length;
  for (let n = 0; n < limit; n++) {
    const d = decide(L, settings, startStep + n, n < forced.length ? forced[n] : null, x.textOf);
    d.step = startStep + n;
    d.tag = msg.tag;
    if (msg.replay && d.forced) d.replay = true;
    post({ type: 'step', ...d });
    if (END_IDS[msg.model].has(d.id)) { post({ type: 'done', tag: msg.tag, reason: 'end' }); return; }
    if (n + 1 >= limit) break;
    L = x.m.forward(d.id, pos++);
    await yieldNow();
    if (my !== runId) return;
  }
  post({ type: 'done', tag: msg.tag, reason: 'length' });
}

// Generates from prompt + prefix. `forced` ids are taken first, then the model samples.
async function run(msg, my) {
  const x = M[msg.model];
  if (!x) throw new Error('The model is not loaded yet');
  const { mode, text, prefix = [], forced = [], settings, maxNew = 120, stopAfterForced = false, startStep = 0 } = msg;
  const tokText = x.textOf;
  const pIds = Array.from(promptIds(x, mode, text), Number);
  if (!pIds.length) throw new Error('Empty prompt');
  post({ type: 'run', tag: msg.tag, promptLen: pIds.length, promptTokens: msg.withPrompt ? pIds.map(tokText) : undefined, promptIdList: msg.withPrompt ? pIds : undefined });
  if (x.kind === 'tiny') return runTiny(x, msg, my, pIds);
  const { model } = x;
  const ids = pIds.concat(prefix);

  let step = startStep;
  let n = 0;
  const limit = stopAfterForced ? forced.length : maxNew;
  if (limit <= 0) { post({ type: 'done', tag: msg.tag, reason: 'length' }); return; }
  const eos = new Set([2, 0].filter((x) => x != null));

  class Pick extends T.LogitsProcessor {
    _call(_ids, logits) {
      const L = logits.data;
      const d = decide(L, settings, step, n < forced.length ? forced[n] : null, tokText);
      d.step = step;
      d.tag = msg.tag;
      if (msg.replay && d.forced) d.replay = true;
      post({ type: 'step', ...d });
      L.fill(-Infinity);
      L[d.id] = 0;
      step++; n++;
      return logits;
    }
  }
  class Stop extends T.StoppingCriteria {
    _call(all) { return all.map(() => my !== runId || n >= limit); }
  }

  const input_ids = new T.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
  const attention_mask = new T.Tensor('int64', new BigInt64Array(ids.length).fill(1n), [1, ids.length]);
  try {
    await model.generate({
      input_ids, attention_mask,
      max_new_tokens: limit,
      do_sample: false,
      repetition_penalty: 1,
      eos_token_id: [...eos],
      logits_processor: [new Pick()],
      stopping_criteria: [new Stop()],
    });
  } catch (e) {
    if (my === runId) post({ type: 'error', text: String(e?.message || e) });
    return;
  }
  if (my === runId) post({ type: 'done', tag: msg.tag, reason: n >= limit ? 'length' : 'end' });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') await load(m.model);
    else if (m.type === 'run') {
      const my = ++runId; // the run in progress stops at its next step
      chain = chain.then(() => (my === runId ? run(m, my) : null)).catch((err) => post({ type: 'error', tag: m.tag, text: String(err?.message || err) }));
    } else if (m.type === 'stop') runId++;
  } catch (err) {
    post({ type: 'error', text: String(err?.message || err) });
  }
};
