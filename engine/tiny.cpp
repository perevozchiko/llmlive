// LLM Live tiny engine: a Llama-architecture forward pass in freestanding C++,
// compiled to WebAssembly with SIMD. No libc, no runtime: ~10 KB of wasm.
// Reads the llama2.c checkpoint format (legacy v0, fp32), which is what the
// TinyStories "tinyllamas" models use. One model per wasm instance.
//
// Build: see build.sh. The JavaScript side copies the checkpoint into memory
// obtained from alloc(), calls init(), fills the RoPE table, then calls forward().

#include <wasm_simd128.h>

typedef unsigned int u32;
typedef unsigned long size_t_;

extern "C" unsigned char __heap_base;

namespace {

u32 heap_top = 0;

struct Config {
  int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
};

struct Weights {
  const float *tok_emb, *rms_att, *wq, *wk, *wv, *wo, *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
};

struct State {
  float *x, *xb, *xb2, *hb, *hb2, *q, *att, *logits, *key_cache, *value_cache;
  float *rope;  // (seq_len, head_size/2, 2): cos, sin
};

Config cfg;
Weights w;
State s;

void* bump(u32 n) {
  if (!heap_top) heap_top = (u32)(size_t_)&__heap_base;
  heap_top = (heap_top + 15u) & ~15u;
  u32 p = heap_top;
  heap_top += n;
  u32 need = (heap_top + 65535u) / 65536u;
  u32 have = (u32)__builtin_wasm_memory_size(0);
  if (need > have && __builtin_wasm_memory_grow(0, need - have) == (u32)-1) return nullptr;
  return (void*)(size_t_)p;
}

float* zeros(u32 count) {
  float* p = (float*)bump(count * 4u);
  if (p) for (u32 i = 0; i < count; i++) p[i] = 0.0f;
  return p;
}

// exp(x) for the softmax and SiLU: 2^(x*log2e) split into integer and fraction.
inline float fexp(float x) {
  if (x < -87.0f) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  float t = x * 1.4426950408889634f;
  float fi = __builtin_floorf(t);
  float f = t - fi;
  float p = 1.0f + f * (0.6931471825f + f * (0.2402265070f + f * (0.0555041087f +
            f * (0.0096181291f + f * (0.0013333558f + f * 0.0001540353f)))));
  union { float f; int i; } u;
  u.i = ((int)fi + 127) << 23;
  return p * u.f;
}

inline float hsum(v128_t v) {
  return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
         wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}

inline float dot(const float* a, const float* b, int n) {
  v128_t acc0 = wasm_f32x4_splat(0.0f), acc1 = wasm_f32x4_splat(0.0f);
  int j = 0;
  for (; j + 8 <= n; j += 8) {
    acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(a + j), wasm_v128_load(b + j)));
    acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(a + j + 4), wasm_v128_load(b + j + 4)));
  }
  for (; j + 4 <= n; j += 4)
    acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(a + j), wasm_v128_load(b + j)));
  float r = hsum(wasm_f32x4_add(acc0, acc1));
  for (; j < n; j++) r += a[j] * b[j];
  return r;
}

// W (d,n) @ x (n,) -> out (d,)
void matmul(float* out, const float* x, const float* W, int n, int d) {
  for (int i = 0; i < d; i++) out[i] = dot(W + (size_t_)i * n, x, n);
}

void rmsnorm(float* o, const float* x, const float* weight, int size) {
  float ss = dot(x, x, size) / size + 1e-5f;
  ss = 1.0f / __builtin_sqrtf(ss);
  for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

void softmax(float* x, int size) {
  float m = x[0];
  for (int i = 1; i < size; i++) if (x[i] > m) m = x[i];
  float sum = 0.0f;
  for (int i = 0; i < size; i++) { x[i] = fexp(x[i] - m); sum += x[i]; }
  float inv = 1.0f / sum;
  for (int i = 0; i < size; i++) x[i] *= inv;
}

}  // namespace

extern "C" {

__attribute__((export_name("alloc"))) void* alloc(u32 n) { return bump(n); }

// file points at the start of a llama2.c checkpoint already copied into memory.
// Returns 0 on success, a negative code otherwise.
__attribute__((export_name("init"))) int init(const unsigned char* file, u32 file_size) {
  if (file_size < 28) return -1;
  const int* h = (const int*)file;
  cfg = {h[0], h[1], h[2], h[3], h[4], h[5], h[6]};
  bool shared = cfg.vocab_size > 0;
  if (cfg.vocab_size < 0) cfg.vocab_size = -cfg.vocab_size;
  if (cfg.dim <= 0 || cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.dim % cfg.n_heads ||
      cfg.n_heads % cfg.n_kv_heads || cfg.seq_len <= 0 || cfg.vocab_size <= 0)
    return -2;
  int head_size = cfg.dim / cfg.n_heads;
  size_t_ kv_dim = (size_t_)head_size * cfg.n_kv_heads;
  size_t_ L = cfg.n_layers, D = cfg.dim, H = cfg.hidden_dim, V = cfg.vocab_size;

  const float* p = (const float*)(file + 28);
  w.tok_emb = p; p += V * D;
  w.rms_att = p; p += L * D;
  w.wq = p; p += L * D * D;
  w.wk = p; p += L * D * kv_dim;
  w.wv = p; p += L * D * kv_dim;
  w.wo = p; p += L * D * D;
  w.rms_ffn = p; p += L * D;
  w.w1 = p; p += L * D * H;
  w.w2 = p; p += L * H * D;
  w.w3 = p; p += L * D * H;
  w.rms_final = p; p += D;
  p += (size_t_)cfg.seq_len * head_size / 2;  // legacy freq_cis_real
  p += (size_t_)cfg.seq_len * head_size / 2;  // legacy freq_cis_imag
  w.wcls = shared ? w.tok_emb : p;
  if (!shared) p += V * D;
  if ((const unsigned char*)p > file + file_size) return -3;

  s.x = zeros(D); s.xb = zeros(D); s.xb2 = zeros(D);
  s.hb = zeros(H); s.hb2 = zeros(H); s.q = zeros(D);
  s.att = zeros((u32)(cfg.n_heads * cfg.seq_len));
  s.logits = zeros((u32)V);
  s.key_cache = zeros((u32)(L * cfg.seq_len * kv_dim));
  s.value_cache = zeros((u32)(L * cfg.seq_len * kv_dim));
  s.rope = zeros((u32)(cfg.seq_len * head_size));
  if (!s.rope) return -4;
  return 0;
}

// Table the caller fills: for pos and i < head_size/2, cos and sin of pos * 10000^(-2i/head_size).
__attribute__((export_name("rope"))) float* rope() { return s.rope; }
__attribute__((export_name("logits"))) float* logits() { return s.logits; }

__attribute__((export_name("forward"))) float* forward(int token, int pos) {
  const int dim = cfg.dim, hidden = cfg.hidden_dim, head_size = dim / cfg.n_heads;
  const int kv_dim = head_size * cfg.n_kv_heads, kv_mul = cfg.n_heads / cfg.n_kv_heads;
  if (token < 0 || token >= cfg.vocab_size || pos < 0 || pos >= cfg.seq_len) return nullptr;
  float* x = s.x;
  const float* row = w.tok_emb + (size_t_)token * dim;
  for (int i = 0; i < dim; i++) x[i] = row[i];
  const float inv_sqrt = 1.0f / __builtin_sqrtf((float)head_size);
  const float* rp = s.rope + (size_t_)pos * head_size;

  for (int l = 0; l < cfg.n_layers; l++) {
    rmsnorm(s.xb, x, w.rms_att + (size_t_)l * dim, dim);
    size_t_ loff = (size_t_)l * cfg.seq_len * kv_dim;
    float* k = s.key_cache + loff + (size_t_)pos * kv_dim;
    float* v = s.value_cache + loff + (size_t_)pos * kv_dim;
    matmul(s.q, s.xb, w.wq + (size_t_)l * dim * dim, dim, dim);
    matmul(k, s.xb, w.wk + (size_t_)l * dim * kv_dim, dim, kv_dim);
    matmul(v, s.xb, w.wv + (size_t_)l * dim * kv_dim, dim, kv_dim);

    for (int i = 0; i < dim; i += 2) {
      int hd = (i % head_size) / 2;
      float fcr = rp[2 * hd], fci = rp[2 * hd + 1];
      float q0 = s.q[i], q1 = s.q[i + 1];
      s.q[i] = q0 * fcr - q1 * fci;
      s.q[i + 1] = q0 * fci + q1 * fcr;
      if (i < kv_dim) {
        float k0 = k[i], k1 = k[i + 1];
        k[i] = k0 * fcr - k1 * fci;
        k[i + 1] = k0 * fci + k1 * fcr;
      }
    }

    for (int hh = 0; hh < cfg.n_heads; hh++) {
      const float* q = s.q + hh * head_size;
      float* att = s.att + hh * cfg.seq_len;
      const size_t_ koff = loff + (size_t_)(hh / kv_mul) * head_size;
      for (int t = 0; t <= pos; t++)
        att[t] = dot(q, s.key_cache + koff + (size_t_)t * kv_dim, head_size) * inv_sqrt;
      softmax(att, pos + 1);
      float* xb = s.xb + hh * head_size;
      for (int i = 0; i < head_size; i++) xb[i] = 0.0f;
      for (int t = 0; t <= pos; t++) {
        const float* vv = s.value_cache + koff + (size_t_)t * kv_dim;
        const float a = att[t];
        for (int i = 0; i < head_size; i++) xb[i] += a * vv[i];
      }
    }

    matmul(s.xb2, s.xb, w.wo + (size_t_)l * dim * dim, dim, dim);
    for (int i = 0; i < dim; i++) x[i] += s.xb2[i];

    rmsnorm(s.xb, x, w.rms_ffn + (size_t_)l * dim, dim);
    matmul(s.hb, s.xb, w.w1 + (size_t_)l * dim * hidden, dim, hidden);
    matmul(s.hb2, s.xb, w.w3 + (size_t_)l * dim * hidden, dim, hidden);
    for (int i = 0; i < hidden; i++) {
      float val = s.hb[i];
      val *= 1.0f / (1.0f + fexp(-val));
      s.hb[i] = val * s.hb2[i];
    }
    matmul(s.xb, s.hb, w.w2 + (size_t_)l * dim * hidden, hidden, dim);
    for (int i = 0; i < dim; i++) x[i] += s.xb[i];
  }

  rmsnorm(x, x, w.rms_final, dim);
  matmul(s.logits, x, w.wcls, dim, cfg.vocab_size);
  return s.logits;
}

}  // extern "C"
