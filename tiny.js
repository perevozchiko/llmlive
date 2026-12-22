// LLM Live: loader and tokenizer for the tiny models, which run on our own C++ engine
// (engine/tiny.cpp compiled to tiny.wasm). Checkpoints use the llama2.c format.

const CACHE = 'llmlive-files-v1';

// Fetches a file with progress, from the browser cache when it is already there.
export async function fetchCached(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* private mode or no Cache API */ }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onProgress?.(buf.length, buf.length);
      return buf;
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status})`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress?.(got, total || got);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  if (cache) { try { await cache.put(url, new Response(buf)); } catch { /* quota */ } }
  return buf;
}

// SentencePiece-style BPE as in llama2.c: start from characters, merge the best-scored pair.
export class Tokenizer {
  constructor(bytes, vocabSize) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const dec = new TextDecoder();
    this.vocab = new Array(vocabSize);
    this.scores = new Float32Array(vocabSize);
    this.index = new Map();
    let o = 4; // max_token_length, unused here
    for (let i = 0; i < vocabSize; i++) {
      this.scores[i] = dv.getFloat32(o, true); o += 4;
      const len = dv.getInt32(o, true); o += 4;
      const s = dec.decode(bytes.subarray(o, o + len)); o += len;
      this.vocab[i] = s;
      if (!this.index.has(s)) this.index.set(s, i);
    }
  }

  encode(text, bos = true) {
    const ids = [];
    if (bos) ids.push(1);
    if (text) ids.push(this.index.get(' '));
    const enc = new TextEncoder();
    for (const ch of text) {
      const id = this.index.get(ch);
      if (id !== undefined) ids.push(id);
      else for (const b of enc.encode(ch)) ids.push(b + 3); // byte fallback
    }
    for (;;) {
      let best = -1e10, bestId = -1, bestIdx = -1;
      for (let i = 0; i < ids.length - 1; i++) {
        if (bos && i === 0) continue; // BOS never merges
        const id = this.index.get(this.vocab[ids[i]] + this.vocab[ids[i + 1]]);
        if (id !== undefined && this.scores[id] > best) { best = this.scores[id]; bestId = id; bestIdx = i; }
      }
      if (bestIdx < 0) break;
      ids.splice(bestIdx, 2, bestId);
    }
    return ids;
  }

  // Text of one token as the page shows it.
  piece(id) {
    if (id === 1) return '<s>';  // start of a story; generated, it means the story is over
    if (id === 2) return '</s>';
    if (id === 0) return '<unk>';
    const s = this.vocab[id] ?? '';
    const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(s);
    if (m) {
      const b = parseInt(m[1], 16);
      return b < 128 ? String.fromCharCode(b) : '�';
    }
    return s;
  }
}

export class TinyModel {
  static async load({ wasmUrl, modelUrl, tokUrl, onProgress }) {
    const sizes = {};
    const report = (k) => (got, total) => {
      sizes[k] = [got, total];
      let g = 0, t = 0;
      for (const [a, b] of Object.values(sizes)) { g += a; t += b; }
      onProgress?.(g, t);
    };
    const [wasmBytes, modelBytes, tokBytes] = await Promise.all([
      fetchCached(wasmUrl, null),
      fetchCached(modelUrl, report('m')),
      fetchCached(tokUrl, report('t')),
    ]);
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const e = instance.exports;
    const ptr = e.alloc(modelBytes.length);
    if (!ptr) throw new Error('Not enough memory for the model');
    new Uint8Array(e.memory.buffer, ptr, modelBytes.length).set(modelBytes);
    const rc = e.init(ptr, modelBytes.length);
    if (rc !== 0) throw new Error('The model file looks damaged (' + rc + ')');
    const h = new Int32Array(modelBytes.buffer, modelBytes.byteOffset, 7);
    const cfg = { dim: h[0], hidden: h[1], layers: h[2], heads: h[3], kvHeads: h[4], vocab: Math.abs(h[5]), seqLen: h[6] };
    const hs = cfg.dim / cfg.heads;
    const rope = new Float32Array(e.memory.buffer, e.rope(), cfg.seqLen * hs);
    for (let pos = 0; pos < cfg.seqLen; pos++) {
      for (let i = 0; i < hs / 2; i++) {
        const f = 1 / Math.pow(10000, (2 * i) / hs);
        rope[pos * hs + 2 * i] = Math.cos(pos * f);
        rope[pos * hs + 2 * i + 1] = Math.sin(pos * f);
      }
    }
    const m = new TinyModel();
    m.e = e;
    m.cfg = cfg;
    m.tok = new Tokenizer(tokBytes, cfg.vocab);
    m.logits = new Float32Array(e.memory.buffer, e.logits(), cfg.vocab);
    return m;
  }

  forward(token, pos) {
    if (!this.e.forward(token, pos)) throw new Error('Out of room: the tiny model reads at most ' + this.cfg.seqLen + ' tokens');
    return this.logits;
  }
}
