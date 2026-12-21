// LLM Live: the model runs here, off the main thread.
// The worker generates ahead of the animation and posts one message per chosen token.

const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
const MODEL = 'HuggingFaceTB/SmolLM2-135M-Instruct';
const REVISION = '12fd25f77366fa6b3b4b768ec3050bf629380bac';
const POOL = 64;   // candidates kept per step (sorted by score)
const SHOW = 10;   // candidates sent to the page

let T, tokenizer, model;
let runId = 0;      // bumps on every new run; older runs stop at their next step
let chain = Promise.resolve(); // runs never overlap on the one model session
const textCache = new Map();

const post = (m) => self.postMessage(m);

function tokText(id) {
  let s = textCache.get(id);
  if (s === undefined) {
    s = tokenizer.decode([id], { skip_special_tokens: false });
    textCache.set(id, s);
  }
  return s;
}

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
function decide(L, s, step, forced) {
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

async function load() {
  post({ type: 'status', text: 'Loading the runtime…' });
  T = await import(LIB);
  T.env.allowLocalModels = false;
  T.env.useBrowserCache = true;
  const files = {};
  const progress = (e) => {
    if (e.status === 'progress' && e.file) {
      files[e.file] = { loaded: e.loaded || 0, total: e.total || 0 };
      let loaded = 0, total = 0;
      for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
      post({ type: 'progress', loaded, total });
    }
  };
  tokenizer = await T.AutoTokenizer.from_pretrained(MODEL, { revision: REVISION, progress_callback: progress });
  model = await T.AutoModelForCausalLM.from_pretrained(MODEL, {
    revision: REVISION, dtype: 'q8', device: 'wasm', progress_callback: progress,
  });
  post({ type: 'status', text: 'Warming up…' });
  // One tiny pass so the first real step is not slow.
  const w = tokenizer('Hi');
  await model.generate({ ...w, max_new_tokens: 1, do_sample: false });
  post({ type: 'ready', vocab: model.config?.vocab_size || 49152 });
}

function promptIds(mode, text) {
  if (mode === 'ask') {
    const rendered = tokenizer.apply_chat_template([{ role: 'user', content: text }], {
      add_generation_prompt: true, tokenize: false,
    });
    return tokenizer.encode(rendered, { add_special_tokens: false });
  }
  return tokenizer.encode(text, { add_special_tokens: false });
}

// Generates from prompt + prefix. `forced` ids are taken first, then the model samples.
async function run(msg, my) {
  const { mode, text, prefix = [], forced = [], settings, maxNew = 120, stopAfterForced = false, startStep = 0 } = msg;
  const pIds = Array.from(promptIds(mode, text), Number);
  if (!pIds.length) throw new Error('Empty prompt');
  const ids = pIds.concat(prefix);
  post({ type: 'run', tag: msg.tag, promptLen: pIds.length, promptTokens: msg.withPrompt ? pIds.map(tokText) : undefined, promptIdList: msg.withPrompt ? pIds : undefined });

  let step = startStep;
  let n = 0;
  const limit = stopAfterForced ? forced.length : maxNew;
  if (limit <= 0) { post({ type: 'done', tag: msg.tag, reason: 'length' }); return; }
  const eos = new Set([2, 0].filter((x) => x != null));

  class Pick extends T.LogitsProcessor {
    _call(_ids, logits) {
      const L = logits.data;
      const d = decide(L, settings, step, n < forced.length ? forced[n] : null);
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
    if (m.type === 'load') await load();
    else if (m.type === 'run') {
      const my = ++runId; // the run in progress stops at its next step
      chain = chain.then(() => (my === runId ? run(m, my) : null)).catch((err) => post({ type: 'error', text: String(err?.message || err) }));
    }
    else if (m.type === 'stop') runId++;
    else if (m.type === 'tokens') {
      post({ type: 'tokens', tokens: Array.from(promptIds(m.mode, m.text), Number).map(tokText) });
    }
  } catch (err) {
    post({ type: 'error', text: String(err?.message || err) });
  }
};
