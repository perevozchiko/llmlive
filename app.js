// LLM Live: page logic. The model lives in worker.js; this file animates what it decides.
{
const $ = (id) => document.getElementById(id);
const MODELS = {
  t260k: { name: '260K', size: '1 MB', vocab: 512, stories: true, about: '260 thousand parameters, trained only on simple stories for small children' },
  t15m: { name: '15M', size: '61 MB', vocab: 32000, stories: true, about: '15 million parameters, trained only on simple stories for small children' },
  smol: { name: '135M', size: '137 MB', vocab: 49152, stories: false, about: '135 million parameters, a small chat assistant' },
};
const SELFTEST = new URLSearchParams(location.search).has('selftest');
const SELFTEST_TEXT = 'Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball. She wanted to play with it, but it was too high.\nLily\'s mom said, "Lily, let\'s go to the park." Lily was sad and didn\'t know what to do. She said, "I want to play with your ball, but I can\'t find it."\nLily was sad and didn\'t know what to do. She said, "I\'m sorry, Lily. I didn\'t know what to do."\nLily didn\'t want to help her mom, so she';
const SPEEDS = [{ name: 'slow', ms: 1400 }, { name: 'normal', ms: 650 }, { name: 'fast', ms: 220 }, { name: 'instant', ms: 0 }];
const MAX_NEW = { ask: 110, complete: 60 };
const SAMPLES = {
  ask: ['Why is the sky blue?', 'Write a haiku about coffee', 'What is the capital of Australia?', 'Name a pet robot', 'Tell me a joke about programmers'],
  complete: ['The capital of France is', 'Once upon a time, a tiny robot', 'The best thing about Mondays is', 'My favorite programming language is'],
  story: ['Once upon a time, there was a little cat', 'Lily and Ben went to the park', 'The big dragon was sad because', 'Tom found a shiny red ball'],
};
const PLACEHOLDER = { ask: 'Ask anything…', complete: 'Start a sentence and let it finish…', story: 'Start a story for small children…' };
const params = new URLSearchParams(location.search);
const RECORD = params.has('record');
if (RECORD) MAX_NEW.ask = MAX_NEW.complete = +params.get('record') || 60;

const S = {
  model: 'smol',       // selected model
  runModel: 'smol',    // model that wrote what is on screen
  ready: {},           // models loaded in the worker
  loadingSet: {},      // models being loaded
  mode: 'ask',
  prompt: '',          // text of the current run
  settings: { temp: 0.7, topk: 40, topp: 0.95, seed: newSeed() },
  speed: 1,
  steps: [],           // shown steps
  queue: [],           // steps decided by the model but not shown yet
  tag: 0,              // id of the current run; messages of older runs are dropped
  playing: true, stepOnce: false,
  sel: null,           // index of the step being inspected
  genDone: true, source: 'none',
  pending: null,       // run asked for before the model was ready
  promptTokens: null,
};

function newSeed() { return (Math.random() * 2 ** 31) >>> 0; }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmtPct = (p) => (p >= 0.995 ? '>99%' : p < 0.001 ? '<0.1%' : p < 0.1 ? (p * 100).toFixed(1) + '%' : Math.round(p * 100) + '%');
const isEnd = (t) => t === '<|im_end|>' || t === '<|endoftext|>' || t === '<s>' || t === '</s>';
const live = () => !!S.ready[S.model];
const vis = (t) => (isEnd(t) ? '⏹ end' : t.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥') || '∅');
const quote = (t) => (isEnd(t) ? 'end of answer' : '“' + t.replace(/\n/g, '↵') + '”');
const tier = (p) => (p < 0.15 ? 's1' : p < 0.5 ? 's2' : 's3');

function toast(text) {
  const t = $('toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.h);
  toast.h = setTimeout(() => (t.hidden = true), 2600);
}

function banner(html) {
  const b = $('banner');
  if (!html) { b.hidden = true; b.innerHTML = ''; return; }
  b.innerHTML = html;
  b.hidden = false;
}

// ---------- worker ----------
const worker = new Worker(new URL('./worker.js?v=10', import.meta.url), { type: 'module' });
worker.onmessage = (e) => onWorker(e.data);
worker.onerror = (e) => modelError(e.message || 'The model could not start in this browser.');

function loadModel(id = S.model) {
  if (S.ready[id] || S.loadingSet[id]) return;
  S.loadingSet[id] = true;
  if (id === S.model) { $('loadBtn').hidden = true; setModel('Loading…'); $('modelBar').style.width = '0%'; }
  worker.postMessage({ type: 'load', model: id });
}

function setModel(text, cls) {
  $('modelText').textContent = text;
  $('model').className = 'model' + (cls ? ' ' + cls : '');
}

function syncModelPill() {
  const m = MODELS[S.model];
  if (S.ready[S.model]) setModel(`${m.name} model ready · runs on your device`, 'ready');
  else if (S.loadingSet[S.model]) setModel(`Loading the ${m.name} model…`);
  else setModel(`${m.name} model not loaded (${m.size})`);
  $('loadBtn').hidden = !!(S.ready[S.model] || S.loadingSet[S.model]);
}

function modelError(text) {
  setModel('Model failed to load', 'error');
  $('loadBtn').textContent = 'Try again';
  $('loadBtn').hidden = false;
  banner(`The live model could not load: ${esc(text)}. Check your connection and try again. A recent Chrome, Edge, Safari or Firefox is needed.`);
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
}

function onWorker(m) {
  const mine = !m.model || m.model === S.model;
  switch (m.type) {
    case 'status': if (mine) setModel(m.text); break;
    case 'progress': {
      if (!mine) break;
      const mb = (x) => (x < 2097152 ? (x / 1048576).toFixed(1) : Math.round(x / 1048576));
      const pct = m.total ? Math.min(100, (m.loaded / m.total) * 100) : 0;
      setModel(m.total ? `Downloading the ${MODELS[S.model].name} model: ${mb(m.loaded)} of ${mb(m.total)} MB` : `Downloading: ${mb(m.loaded)} MB`);
      $('modelBar').style.width = pct + '%';
      break;
    }
    case 'ready':
      S.ready[m.model] = true;
      delete S.loadingSet[m.model];
      if (!mine) break;
      syncModelPill();
      $('go').disabled = false;
      if (SELFTEST && m.model === 't260k') { runSelftest(); break; }
      if (S.pending && S.pending.model === m.model) { const p = S.pending; S.pending = null; if (!p.replay) banner(''); startRun(p); }
      else if (S.source === 'demo') banner('The live model is ready. Tap any word to rewrite the answer from there, or ask your own question.');
      break;
    case 'run':
      if (m.tag !== S.tag) return;
      if (m.promptTokens) { S.promptIds = m.promptIdList; renderPromptTokens(m.promptTokens, m.promptIdList); }
      break;
    case 'step':
      if (m.tag !== S.tag) return;
      if (S.branchFrom && m.step === S.branchFrom.i) {
        // Show the odds the visitor chose from. A fresh pass over the same text can differ
        // slightly, because the 8-bit model quantizes activations over the whole batch.
        const old = S.branchFrom.st;
        const c = old.cands.find((x) => x.id === m.id);
        Object.assign(m, { cands: old.cands, keptMass: old.keptMass, nKept: old.nKept, p: c ? c.p : m.p });
        S.branchFrom = null;
      }
      S.queue.push(m);
      animate();
      break;
    case 'done':
      if (m.tag !== S.tag) return;
      S.genDone = true;
      animate();
      break;
    case 'error':
      if (m.loadFailed) {
        delete S.loadingSet[m.model];
        if (mine) modelError(m.text);
      } else if (m.tag === undefined || m.tag === S.tag) {
        banner('Something went wrong while generating: ' + esc(m.text)); S.genDone = true; renderCaret();
      }
      break;
  }
}

// ---------- runs ----------
function startRun(opts) {
  const { fromStep = 0, forced = [], stopAfterForced = false, fresh = false, replay = false } = opts;
  if (!live()) {
    S.pending = { ...opts, model: S.model };
    if (fresh) { S.runModel = S.model; resetOutput(); }
    loadModel();
    if (!opts.replay) banner(`Your run starts as soon as the ${MODELS[S.model].name} model has loaded. It downloads once (${MODELS[S.model].size}), then it is cached.`);
    return;
  }
  S.tag++;
  S.queue = [];
  S.sel = null;
  S.branchFrom = null;
  S.genDone = false;
  S.playing = true;
  syncPlay();
  if (fresh || S.runModel !== S.model) { S.runModel = S.model; resetOutput(); }
  else if (S.steps.length > fromStep) { S.steps.length = fromStep; renderOut(); }
  S.source = 'live';
  const prefix = S.steps.slice(0, fromStep).map((s) => s.id);
  worker.postMessage({
    type: 'run', tag: S.tag, model: S.model, mode: S.mode, text: S.prompt, prefix, forced,
    settings: { ...S.settings }, maxNew: stopAfterForced ? forced.length : Math.max(1, (opts.maxNew || MAX_NEW[S.mode]) - fromStep),
    stopAfterForced, replay, startStep: fromStep, withPrompt: fresh || !S.promptTokens,
  });
  renderCaret();
}

function resetOutput() {
  S.steps = [];
  S.queue = [];
  S.sel = null;
  S.promptTokens = null;
  $('tokens').innerHTML = '';
  renderOut();
  renderDecision(null);
}

function go(text) {
  const t = (text ?? $('prompt').value).trim();
  if (!t) { $('prompt').focus(); return; }
  $('prompt').value = t;
  S.prompt = t;
  S.tag++;
  S.source = 'live';
  banner('');
  history.replaceState(null, '', location.pathname + location.search);
  startRun({ fresh: true });
  // On a phone the answer and the odds sit below the form: bring them into view.
  if (matchMedia('(max-width:900px)').matches) $('outTitle').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---------- animation ----------
let animating = false;
async function animate() {
  if (animating) return;
  animating = true;
  try {
    while (S.queue.length && (S.playing || S.stepOnce) && S.sel === null) {
      S.stepOnce = false;
      const st = S.queue.shift();
      const tag = S.tag;
      const ms = SPEEDS[S.speed].ms;
      renderDecision(st, ms > 0);
      if (ms) await sleep(ms * 0.55);
      if (tag !== S.tag || S.sel !== null) break;
      placeMarker(st);
      if (ms) await sleep(ms * 0.45);
      if (tag !== S.tag || S.sel !== null) break;
      commit(st);
      if (!ms && S.queue.length % 8 === 0) await sleep(0);
    }
  } finally {
    animating = false;
  }
  renderCaret();
  if (S.genDone && !S.queue.length && S.sel === null) finished();
}

function commit(st) {
  S.steps.push(st);
  const span = tokenSpan(st, S.steps.length - 1);
  span.classList.add('new');
  const out = $('out');
  const caret = out.querySelector('.caret');
  out.insertBefore(span, caret);
  if (!out.querySelector('.tk[tabindex="0"]')) span.tabIndex = 0;
  out.scrollTop = out.scrollHeight;
  $('stepInfo').textContent = stepInfo(st, S.steps.length - 1);
}

function finished() {
  if (finished.tag === S.tag) return;
  finished.tag = S.tag;
  if (SELFTEST && S.selftestTag === S.tag) {
    const text = S.steps.map((x) => x.t).join('').replace(/^ /, '');
    banner(text === SELFTEST_TEXT ? 'SELFTEST PASS: 200 tokens match llama2.c' : 'SELFTEST FAIL: ' + esc(text.slice(0, 300)));
  }
  const last = S.steps[S.steps.length - 1];
  if (last?.replay) banner('That is the whole shared answer. Tap any word to see what else the model could have said there, and rewrite it from that point.');
  if (RECORD && S.source === 'live') showRecording();
}

// ---------- rendering ----------
function tokenSpan(st, i) {
  const s = document.createElement('span');
  s.dataset.i = i;
  s.setAttribute('role', 'button');
  s.tabIndex = -1;
  if (isEnd(st.t)) { s.className = 'tk end'; s.textContent = 'end'; }
  else { s.className = 'tk ' + tier(st.p) + (st.forced && !st.replay ? ' forced' : ''); s.textContent = st.t; }
  s.title = `${fmtPct(st.p)} chance`;
  s.setAttribute('aria-label', `${isEnd(st.t) ? 'end' : st.t.trim() || 'space'}, ${fmtPct(st.p)} chance`);
  return s;
}

function renderOut() {
  const out = $('out');
  out.innerHTML = '';
  if (S.prompt) {
    const p = document.createElement('span');
    if (S.mode === 'ask') { p.className = 'you'; p.innerHTML = '<b>You: </b>'; p.append(S.prompt); }
    else { p.className = 'pre'; p.textContent = S.prompt; }
    out.append(p);
  } else {
    const e = document.createElement('span');
    e.className = 'muted';
    e.textContent = 'Pick an example above or type your own text.';
    out.append(e);
  }
  S.steps.forEach((st, i) => {
    const s = tokenSpan(st, i);
    if (i === 0) s.tabIndex = 0;
    if (i === S.sel) s.classList.add('sel');
    out.append(s);
  });
  const c = document.createElement('span');
  c.className = 'caret';
  out.append(c);
  renderCaret();
}

function renderCaret() {
  const c = $('out').querySelector('.caret');
  if (c) c.hidden = !(S.queue.length || !S.genDone) || S.sel !== null;
}

function stepInfo(st, i) {
  return `word ${i + 1} · ${MODELS[S.runModel].vocab.toLocaleString('en')} options scored · ${st.nKept} left after cuts`;
}

function renderDecision(st, animated = false, inspect = false) {
  const list = $('cands');
  list.innerHTML = '';
  $('strip').querySelectorAll('span').forEach((x) => x.remove());
  $('marker').style.opacity = 0;
  $('strip').hidden = !st;
  if (!st) {
    list.innerHTML = '<li class="empty">When the model writes, its top choices for each next word appear here with their odds.</li>';
    $('diceText').textContent = '';
    $('stepInfo').textContent = '';
    return;
  }
  const maxP = Math.max(...st.cands.map((c) => c.p));
  const rows = st.cands.map((c) => {
    const li = document.createElement('li');
    li.className = 'cand' + (c.k ? '' : ' cut');
    const w = document.createElement('span');
    w.className = 'w';
    w.textContent = vis(c.t);
    const bar = document.createElement('span');
    bar.className = 'bar';
    const fill = document.createElement('i');
    bar.append(fill);
    const pc = document.createElement('span');
    pc.className = 'pc';
    pc.textContent = fmtPct(c.p);
    li.append(w, bar, pc);
    li.dataset.id = c.id;
    const width = Math.max(1.5, (c.p / maxP) * 100) + '%';
    if (animated) requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = width)));
    else fill.style.width = width;
    if (inspect) {
      if (c.id === st.id) {
        li.classList.add('win');
        const tag = document.createElement('span');
        tag.className = 'tag';
        tag.textContent = st.forced && !st.replay ? 'picked by hand' : 'picked';
        li.append(tag);
      } else {
        li.classList.add('alt');
        li.tabIndex = 0;
        li.setAttribute('role', 'button');
        li.setAttribute('aria-label', `Rewrite from here with ${quote(c.t)}`);
        const tag = document.createElement('span');
        tag.className = 'tag muted';
        tag.textContent = c.k ? 'tap to take this path' : 'cut before the roll · tap to force it';
        li.append(tag);
        const pick = () => branch(S.sel, c.id);
        li.onclick = pick;
        li.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } };
      }
    }
    return li;
  });
  list.append(...rows);

  // The dice strip: one segment per candidate that survived the cuts.
  const strip = $('strip');
  const kept = st.cands.filter((c) => c.k);
  let shown = 0;
  for (const c of kept) {
    const seg = document.createElement('span');
    const f = c.p / st.keptMass;
    shown += f;
    seg.style.width = f * 100 + '%';
    seg.dataset.id = c.id;
    seg.title = vis(c.t);
    if (inspect && c.id === st.id) seg.className = 'win';
    strip.insertBefore(seg, $('marker'));
  }
  if (shown < 0.999) {
    const rest = document.createElement('span');
    rest.style.width = (1 - shown) * 100 + '%';
    rest.style.opacity = 0.15;
    strip.insertBefore(rest, $('marker'));
  }
  $('diceText').textContent = inspect ? diceText(st) : 'Rolling…';
  if (inspect) placeMarker(st, true);
  $('stepInfo').textContent = stepInfo(st, inspect ? S.sel : S.steps.length);
}

function diceText(st) {
  if (st.replay) return `In the shared answer this was ${quote(st.t)}, which had a ${fmtPct(st.p)} chance.`;
  if (st.forced) return `This word was picked by hand, so no dice were rolled. The model gave it ${fmtPct(st.p)}.`;
  if (st.draw == null) return `Temperature 0: no dice. It always takes the top word, ${quote(st.t)}.`;
  return `Dice roll ${st.draw.toFixed(2)} landed on ${quote(st.t)}, which had a ${fmtPct(st.p)} chance.`;
}

function placeMarker(st, instant = false) {
  const m = $('marker');
  const segs = [...$('strip').querySelectorAll('span[data-id]')];
  segs.forEach((s) => s.classList.toggle('win', Number(s.dataset.id) === st.id));
  const rows = [...$('cands').children];
  rows.forEach((r) => r.classList.toggle('win', Number(r.dataset.id) === st.id));
  $('diceText').textContent = diceText(st);
  let x;
  if (st.draw != null && !st.forced) x = st.draw;
  else {
    let acc = 0;
    x = null;
    for (const c of st.cands.filter((c) => c.k)) {
      const f = c.p / st.keptMass;
      if (c.id === st.id) { x = acc + f / 2; break; }
      acc += f;
    }
  }
  if (x == null) { m.style.opacity = 0; return; }
  if (instant) { m.style.transition = 'none'; m.style.left = x * 100 + '%'; m.offsetWidth; m.style.transition = ''; }
  else m.style.left = x * 100 + '%';
  m.style.opacity = 1;
}

function renderPromptTokens(tokens, ids) {
  S.promptTokens = tokens;
  const box = $('tokens');
  box.innerHTML = '';
  tokens.forEach((t, i) => {
    const s = document.createElement('span');
    s.textContent = t === '<s>' ? '<s>' : vis(t);
    const n = document.createElement('small');
    n.textContent = ids ? ids[i] : '';
    s.append(n);
    box.append(s);
  });
  $('tokView').querySelector('summary').textContent = `How the model sees your text: ${tokens.length} tokens`;
}

// ---------- inspecting and branching ----------
function inspect(i) {
  if (i < 0 || i >= S.steps.length) return;
  S.sel = i;
  S.playing = false;
  syncPlay();
  $('out').querySelectorAll('.tk.sel').forEach((x) => x.classList.remove('sel'));
  $('out').querySelector(`.tk[data-i="${i}"]`)?.classList.add('sel');
  renderDecision(S.steps[i], false, true);
  renderCaret();
  if (!S.ready[S.runModel]) toast('Rewriting works once the live model has loaded.');
}

function branch(i, id) {
  if (S.runModel !== S.model) { toast('This answer came from another model. Ask again to rewrite it with this one.'); return; }
  if (!live()) { toast('The live model is still loading. Try again in a moment.'); loadModel(); return; }
  S.sel = null;
  const st = S.steps[i];
  startRun({ fromStep: i, forced: [id] });
  S.branchFrom = { i, st };
  toast('New path: the model continues from your pick.');
}

function syncPlay() {
  $('play').textContent = S.playing ? 'Pause' : 'Play';
  $('play').setAttribute('aria-label', S.playing ? 'Pause' : 'Play');
}

// ---------- share ----------
function b64e(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  bytes.forEach((b) => (bin += String.fromCharCode(b)));
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
function b64d(s) {
  const bin = atob(s.replace(/-/g, '+').replace(/_/g, '/'));
  return new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0)));
}

async function share() {
  if (!S.steps.length) { toast('Let it write something first.'); return; }
  const data = { md: S.runModel, m: S.mode, q: S.prompt, t: S.settings.temp, k: S.settings.topk, p: S.settings.topp, s: S.settings.seed, g: S.steps.map((s) => s.id.toString(36)).join('.') };
  const url = location.origin + location.pathname + '#r=' + b64e(JSON.stringify(data));
  const text = 'Watch a tiny AI pick every word of this answer, and see what else it almost said:';
  try {
    if (navigator.share && matchMedia('(pointer:coarse)').matches) { await navigator.share({ title: 'LLM Live', text, url }); return; }
  } catch { /* fall back to copying */ }
  try { await navigator.clipboard.writeText(url); toast('Link copied. It replays this exact answer.'); }
  catch { prompt('Copy this link', url); }
}

function readShared() {
  const m = location.hash.match(/^#r=([\w-]+)/);
  if (!m) return null;
  try {
    const d = JSON.parse(b64d(m[1]));
    const model = MODELS[d.md] ? d.md : 'smol';
    const ids = String(d.g || '').split('.').filter(Boolean).map((x) => parseInt(x, 36)).filter((x) => Number.isFinite(x) && x >= 0 && x < MODELS[model].vocab);
    if (typeof d.q !== 'string' || !d.q || !ids.length) return null;
    return {
      model, mode: d.m === 'complete' || MODELS[model].stories ? 'complete' : 'ask', prompt: d.q.slice(0, 400), ids: ids.slice(0, 400),
      settings: { temp: clamp(+d.t, 0, 2, 0.7), topk: Math.round(clamp(+d.k, 1, 50, 40)), topp: clamp(+d.p, 0.1, 1, 0.95), seed: (+d.s >>> 0) || newSeed() },
    };
  } catch { return null; }
}
const clamp = (v, lo, hi, def) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : def);

// ---------- demo replay (plays at once, before the model has loaded) ----------
async function playDemo() {
  if (S.model !== 'smol') return false;
  let d;
  try {
    const r = await fetch('demo.json');
    if (!r.ok) return false;
    d = await r.json();
  } catch { return false; }
  setMode(d.m);
  $('prompt').value = d.q;
  S.prompt = d.q;
  S.settings = { ...d.st };
  syncKnobs();
  S.tag++;
  S.runModel = 'smol';
  resetOutput();
  if (d.pt) { S.promptIds = d.pi; renderPromptTokens(d.pt, d.pi); }
  S.source = 'demo';
  S.genDone = true;
  S.queue = unpackDemo(d).map((s) => ({ ...s, tag: S.tag }));
  if (!live()) banner('A replay recorded from this same model is playing while the live model loads. Then you can ask your own questions.');
  animate();
  return true;
}

function showRecording() {
  // Compact trace for demo.json: cut at the last full stop, 3 significant digits.
  let n = S.steps.length;
  for (let i = S.steps.length - 1; i > 8; i--) if (/[.!?]\s*$/.test(S.steps[i].t)) { n = i + 1; break; }
  const steps = S.steps.slice(0, n);
  const r = (x) => +x.toPrecision(3);
  const dict = {};
  const s = steps.map((st) => {
    dict[st.id] = st.t;
    const c = st.cands.slice(0, 6).flatMap((x) => { dict[x.id] = x.t; return [x.id, r(x.p), x.k]; });
    return [st.id, r(st.p), st.draw == null ? null : +st.draw.toFixed(3), r(st.keptMass), st.nKept, c];
  });
  const data = { md: S.runModel, m: S.mode, q: S.prompt, st: S.settings, pt: S.promptTokens, pi: S.promptIds, d: dict, s };
  const ta = document.createElement('textarea');
  ta.id = 'recording';
  ta.rows = 6;
  ta.style.width = '100%';
  ta.value = JSON.stringify(data);
  $('banner').hidden = false;
  $('banner').replaceChildren(ta);
}

function unpackDemo(d) {
  return d.s.map(([id, p, draw, keptMass, nKept, c]) => {
    const cands = [];
    for (let i = 0; i < c.length; i += 3) cands.push({ id: c[i], t: d.d[c[i]], p: c[i + 1], k: c[i + 2] });
    return { id, t: d.d[id], p, draw, keptMass, nKept, cands, forced: false };
  });
}

// ---------- model size ----------
function renderSizes() {
  const box = $('sizes');
  box.innerHTML = '';
  for (const [id, m] of Object.entries(MODELS)) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'size';
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', id === S.model);
    b.title = m.about;
    b.innerHTML = `<b></b><small></small>`;
    b.querySelector('b').textContent = m.name;
    b.querySelector('small').textContent = m.size;
    b.onclick = () => chooseModel(id, true);
    box.append(b);
  }
  $('sizeNote').textContent = MODELS[S.model].about + '.';
}

function chooseModel(id, rerun) {
  if (id === S.model) return;
  const wasStoryless = !MODELS[S.model].stories;
  const oldMode = S.mode;
  S.model = id;
  worker.postMessage({ type: 'stop' });
  renderSizes();
  setMode(MODELS[id].stories ? 'complete' : S.mode);
  syncModelPill();
  loadModel(id);
  if (!rerun) return;
  // Same text, new brain: run the current prompt again so the answers can be compared.
  let text = $('prompt').value.trim();
  if (MODELS[id].stories && (oldMode === 'ask' || !text) && wasStoryless) text = SAMPLES.story[0];
  if (!MODELS[id].stories && !text) text = SAMPLES.ask[0];
  if (text) go(text);
}

function runSelftest() {
  // Greedy 200 tokens from an empty prompt must match llama2.c's own test (test_all.py).
  S.prompt = '';
  S.settings = { ...S.settings, temp: 0 };
  syncKnobs();
  S.tag++;
  S.runModel = S.model;
  resetOutput();
  S.selftestTag = S.tag + 1;
  startRun({ fresh: false, maxNew: 200 });
}

// ---------- controls ----------
function setMode(mode) {
  if (MODELS[S.model].stories) mode = 'complete';
  S.mode = mode;
  const kind = MODELS[S.model].stories ? 'story' : mode;
  $('modeAsk').setAttribute('aria-selected', mode === 'ask');
  $('modeComplete').setAttribute('aria-selected', mode === 'complete');
  $('modeAsk').disabled = MODELS[S.model].stories;
  $('modeAsk').title = MODELS[S.model].stories ? 'The tiny models can only continue stories' : '';
  $('modeComplete').textContent = MODELS[S.model].stories ? 'Start a story' : 'Finish my sentence';
  $('prompt').placeholder = PLACEHOLDER[kind];
  const box = $('samples');
  box.innerHTML = '';
  for (const s of SAMPLES[kind]) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = s;
    b.onclick = () => go(s);
    box.append(b);
  }
}

function syncKnobs() {
  const { temp, topk, topp } = S.settings;
  $('temp').value = temp; $('tempV').textContent = temp.toFixed(2).replace(/0$/, '');
  $('topk').value = topk; $('topkV').textContent = topk;
  $('topp').value = topp; $('toppV').textContent = topp.toFixed(2);
  $('speed').value = S.speed; $('speedV').textContent = SPEEDS[S.speed].name;
}

let knobTimer;
function onKnob() {
  S.settings.temp = +$('temp').value;
  S.settings.topk = +$('topk').value;
  S.settings.topp = +$('topp').value;
  syncKnobs();
  clearTimeout(knobTimer);
  knobTimer = setTimeout(() => {
    // New odds apply to everything the model has not shown yet.
    if (!live() || !S.prompt || S.source !== 'live' || S.runModel !== S.model) return;
    const last = S.steps[S.steps.length - 1];
    if (S.genDone && !S.queue.length && last && isEnd(last.t)) return;
    startRun({ fromStep: S.steps.length });
  }, 300);
}

$('modeAsk').onclick = () => setMode('ask');
$('modeComplete').onclick = () => setMode('complete');
$('form').onsubmit = (e) => { e.preventDefault(); go(); };
$('prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); go(); } });
['temp', 'topk', 'topp'].forEach((id) => $(id).addEventListener('input', onKnob));
$('speed').addEventListener('input', () => { S.speed = +$('speed').value; syncKnobs(); });
$('play').onclick = () => {
  if (S.sel !== null) {
    S.sel = null;
    $('out').querySelectorAll('.tk.sel').forEach((x) => x.classList.remove('sel'));
    const last = S.steps[S.steps.length - 1];
    if (!S.queue.length && last) renderDecision(last, false, false), placeMarker(last, true);
  }
  S.playing = !S.playing;
  syncPlay();
  animate();
};
$('step').onclick = () => {
  if (S.sel !== null) { S.sel = null; $('out').querySelectorAll('.tk.sel').forEach((x) => x.classList.remove('sel')); }
  S.playing = false; S.stepOnce = true; syncPlay(); animate();
  if (!S.queue.length) toast(S.genDone ? 'That was the last word.' : 'Thinking…');
};
$('reroll').onclick = () => {
  if (!S.prompt) { toast('Ask something first.'); return; }
  S.settings.seed = newSeed();
  startRun({ fresh: false, fromStep: 0 });
};
$('share').onclick = share;
$('loadBtn').onclick = () => loadModel();
$('out').addEventListener('click', (e) => {
  const t = e.target.closest('.tk');
  if (t) inspect(Number(t.dataset.i));
});
// Words are one tab stop: arrows move between them, Enter opens one.
$('out').addEventListener('keydown', (e) => {
  const t = e.target.closest('.tk');
  if (!t) return;
  const i = Number(t.dataset.i);
  let j = null;
  if (e.key === 'ArrowRight') j = i + 1;
  else if (e.key === 'ArrowLeft') j = i - 1;
  else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inspect(i); return; }
  if (j === null) return;
  const n = $('out').querySelector(`.tk[data-i="${j}"]`);
  if (n) { e.preventDefault(); t.tabIndex = -1; n.tabIndex = 0; n.focus(); }
});
$('out').addEventListener('focusin', (e) => { if (e.target.classList?.contains('tk')) $('out').querySelectorAll('.tk[tabindex="0"]').forEach((x) => x !== e.target && (x.tabIndex = -1)); });

// ---------- start ----------
const conn = navigator.connection;
const metered = conn && (conn.saveData || conn.type === 'cellular');
const shared = readShared();
if (SELFTEST) S.model = 't260k';
else if (shared) S.model = shared.model;
else if (metered) S.model = 't260k';
renderSizes();
setMode(MODELS[S.model].stories ? 'complete' : 'ask');
syncKnobs();
renderOut();
renderDecision(null);
syncModelPill();
if (!metered || S.model !== 'smol') loadModel();

if (SELFTEST) {
  // runs on 'ready'
} else if (shared) {
  setMode(shared.mode);
  $('prompt').value = shared.prompt;
  S.prompt = shared.prompt;
  S.settings = shared.settings;
  syncKnobs();
  S.runModel = S.model;
  resetOutput();
  banner('Someone shared this answer with you. It replays word by word once the model has loaded. Tap any word to see what else it could have said.');
  startRun({ fresh: true, forced: shared.ids, stopAfterForced: true, replay: true });
} else if (RECORD) {
  $('prompt').value = SAMPLES.ask[0];
} else if (S.model !== 'smol') {
  go(SAMPLES.story[0]);
} else {
  playDemo().then((ok) => {
    if (!ok) { $('prompt').value = SAMPLES.ask[0]; }
  });
}
}
