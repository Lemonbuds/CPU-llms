/* BitNet b1.58 2B-4T on x86 with AVX-512: one body, several ways to read its weights, one definition of the output.
 *
 *   gcc -O3 -march=native -shared -fPIC -pthread bitnet_x86.c -o bitnet_x86.so -lm
 *
 * Every body mode computes the same integer dot products and the same float operations on them, so the final state is
 * bit-identical across modes. The next token is the lowest-numbered argmax of the float64 product of the BF16 head with
 * the final state, in every head mode except HEAD_INT8, which is the usual approximate 8-bit head.
 * bitnet.py drives this file. */
#include "engine.h"
#include "head.h"

enum { D = 2560, F = 6912, NL = 30, NH = 20, NKV = 5, HD = 128, MAXT = 4096 };
enum { P_QKV, P_ATT, P_O, P_GATE_UP, P_DOWN, P_HEAD, P_NORM, P_N };

typedef struct {
    uint8_t *qkv[2], *o[2], *gate[2], *up[2], *down_row[2], *down_col[2];
    float sq, sk, sv, so, sg, su, sd;
    float n_in[D], n_att[D], n_post[D], n_ffn[F];
    float *K, *V;                                  /* [kv head][position][HD] */
    int order[F];                                  /* engine neuron i is neuron order[i] of the checkpoint */
} layer;

typedef struct {                                   /* one per thread */
    int8_t q[D + 64] __attribute__((aligned(64))); int32_t a[F], b[F]; int list[F + 64]; float f[F] __attribute__((aligned(64))), w[MAXT + 16] __attribute__((aligned(64)));
    int32_t acc[D] __attribute__((aligned(64))); float mx; int32_t sum; long n_up, n_down;
} scratch;

typedef struct {
    pool *p; int nth, fmt, skip, ahead;
    layer L[NL]; float n_out[D]; const uint16_t *E; int V;
    float cs[MAXT][HD];                            /* cos in 0..63, sin in 64..127 */
    float x[D] __attribute__((aligned(64))), h[D] __attribute__((aligned(64))); int pos;
    int32_t ikv[1280] __attribute__((aligned(64))); float att[D] __attribute__((aligned(64))), hid[F] __attribute__((aligned(64))), ss[F / 64];
    int8_t q8[7168] __attribute__((aligned(64))); scratch *ts[64]; int32_t *acc[64];
    uint32_t *act_up, *act_down;                   /* optional counts per layer and neuron */
    double t[P_N]; long n_up, n_down, n_tok;
    head_ctx *hd; int head_mode;
    int32_t kv_cap;
} model;

/* ------------------------------------------------------------------ float pieces, identical in every mode */
/* RMS norm with gain g, then the layer's own 8-bit per-token quantiser. Returns 127 / max|f|. */
static float norm_quant(const float *x, const float *g, int n, float *f, int8_t *q, int32_t *sum) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < n; i += 64) {
        __m512 a = _mm512_loadu_ps(x + i), b = _mm512_loadu_ps(x + i + 16), c = _mm512_loadu_ps(x + i + 32), d = _mm512_loadu_ps(x + i + 48);
        s0 = _mm512_fmadd_ps(a, a, s0); s1 = _mm512_fmadd_ps(b, b, s1); s2 = _mm512_fmadd_ps(c, c, s2); s3 = _mm512_fmadd_ps(d, d, s3);
    }
    float inv = 1.0f / sqrtf(_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))) / (float)n + 1e-5f);
    __m512 I = _mm512_set1_ps(inv), m = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) { __m512 v = _mm512_mul_ps(_mm512_loadu_ps(g + i), _mm512_mul_ps(_mm512_loadu_ps(x + i), I)); _mm512_store_ps(f + i, v); m = _mm512_max_ps(m, _mm512_abs_ps(v)); }
    float mx = _mm512_reduce_max_ps(m), gain = 127.0f / (mx > 1e-5f ? mx : 1e-5f);
    __m512 G = _mm512_set1_ps(gain); __m512i S = _mm512_setzero_si512();
    for (int i = 0; i < n; i += 16) {
        __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(f + i), G));
        S = _mm512_add_epi32(S, v); _mm_storeu_si128((void *)(q + i), _mm512_cvtsepi32_epi8(v));
    }
    *sum = _mm512_reduce_add_epi32(S);
    return gain;
}
/* exp for x <= 0, degree-6 polynomial after range reduction; relative error below 3e-7 */
INL __m512 exp_ps(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860682030941723212e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1));
    return _mm512_scalef_ps(p, n);
}
static void scale_i32(const int32_t *a, float s, float *o, int n) { __m512 S = _mm512_set1_ps(s); for (int i = 0; i < n; i += 16) _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_cvtepi32_ps(LD(a + i)), S)); }
/* rotary embedding of one 128-wide head: pairs (j, j+64) */
static void rope(const float *cs, const float *v, float *o) {
    for (int j = 0; j < 64; j += 16) {
        __m512 a = _mm512_loadu_ps(v + j), b = _mm512_loadu_ps(v + j + 64), c = _mm512_loadu_ps(cs + j), s = _mm512_loadu_ps(cs + j + 64);
        _mm512_storeu_ps(o + j, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c))); _mm512_storeu_ps(o + j + 64, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
}

static float square_sum64(const float *x) {
    __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16), c = _mm512_loadu_ps(x + 32), d = _mm512_loadu_ps(x + 48);
    return _mm512_reduce_add_ps(_mm512_fmadd_ps(d, d, _mm512_fmadd_ps(c, c, _mm512_fmadd_ps(b, b, _mm512_mul_ps(a, a)))));
}
static float dot128(const float *a, const float *b) {
    __m512 s[4]; for (int k = 0; k < 4; k++) s[k] = _mm512_mul_ps(_mm512_loadu_ps(a + 16 * k), _mm512_loadu_ps(b + 16 * k));
    for (int k = 0; k < 4; k++) s[k] = _mm512_fmadd_ps(_mm512_loadu_ps(a + 64 + 16 * k), _mm512_loadu_ps(b + 64 + 16 * k), s[k]);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}
/* One query head over T positions: the first T-1 keys and values come from the cache, the last ones from k1 and v1. */
static void attend(const float *q, const float *K, const float *V, const float *k1, const float *v1, int T, float *w, float *out) {
    for (int t = 0; t < T; t++) w[t] = dot128(q, t < T - 1 ? K + (size_t)t * HD : k1) * 0.08838834764831845f;
    for (int t = T; t & 15; t++) w[t] = -1e30f;
    __m512 mx = _mm512_set1_ps(-1e30f), sum = _mm512_setzero_ps(), o[8];
    for (int t = 0; t < T; t += 16) mx = _mm512_max_ps(mx, _mm512_load_ps(w + t));
    mx = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
    for (int t = 0; t < T; t += 16) { __mmask16 k = T - t >= 16 ? 0xFFFF : (__mmask16)((1u << (T - t)) - 1); __m512 e = _mm512_maskz_mov_ps(k, exp_ps(_mm512_sub_ps(_mm512_load_ps(w + t), mx))); _mm512_store_ps(w + t, e); sum = _mm512_add_ps(sum, e); }
    const __m512 inv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(sum)); for (int k = 0; k < 8; k++) o[k] = _mm512_setzero_ps();
    for (int t = 0; t < T; t += 16) _mm512_store_ps(w + t, _mm512_mul_ps(_mm512_load_ps(w + t), inv));
    for (int t = 0; t < T; t++) { const float *v = t < T - 1 ? V + (size_t)t * HD : v1; __m512 c = _mm512_set1_ps(w[t]); for (int k = 0; k < 8; k++) o[k] = _mm512_fmadd_ps(c, _mm512_loadu_ps(v + 16 * k), o[k]); }
    for (int k = 0; k < 8; k++) _mm512_storeu_ps(out + 16 * k, o[k]);
}

/* ------------------------------------------------------------------ one token */
static inline void split(int n, int g, int tid, int nth, int *a, int *b) { int u = (n + g - 1) / g; *a = u * tid / nth * g; *b = u * (tid + 1) / nth * g; if (*b > n) *b = n; if (*a > n) *a = n; }
static void add_scaled(float *x, const int32_t *y, float s, int a, int b) { __m512 S = _mm512_set1_ps(s); for (int i = a; i < b; i += 16) _mm512_storeu_ps(x + i, _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_mul_ps(_mm512_cvtepi32_ps(LD(y + i)), S))); }
static const int32_t IOTA[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

#define LAP(ph) do { if (!tid) { double n_ = now_s(); m->t[ph] += n_ - t0; t0 = n_; } } while (0)
/* The 30 layers, run by every thread together. A thread quantises shared vectors for itself, computes the rows of its own
 * heads and neurons, and keeps their results: only x, the attention output and a few sums cross between cores. */
static void body_part(void *v, int tid, int nth) {
    model *m = v; scratch *s = m->ts[tid]; const int fmt = m->fmt, rb = rec_bytes(fmt, D), T = m->pos + 1; const float *cs = m->cs[m->pos]; double t0 = tid ? 0 : now_s();
    int h0, h1, k0, k1, o0, o1, f0, f1; split(NH, 1, tid, nth, &h0, &h1); split(1280, 8, tid, nth, &k0, &k1); split(D, 64, tid, nth, &o0, &o1); split(F, 64, tid, nth, &f0, &f1);
    for (int li = 0; li < NL; li++) {
        layer *l = &m->L[li]; int32_t sa; float g = norm_quant(m->x, l->n_in, D, s->f, s->q, &sa); LAP(P_NORM);
        rows_dense(fmt, l->qkv[fmt], rb, h0 * HD, h1 * HD, s->q, sa, s->a); rows_dense(fmt, l->qkv[fmt] + (size_t)2560 * rb, rb, k0, k1, s->q, sa, m->ikv);
        pool_barrier(m->p); LAP(P_QKV);
        float f[HD], q[HD], kr[HD], vr[HD];
        for (int h = h0; h < h1; h++) {
            const int c = h / 4; float *K = l->K + (size_t)c * m->kv_cap * HD, *V = l->V + (size_t)c * m->kv_cap * HD;
            if (h == h0 || h % 4 == 0) {                     /* the new key and value; whoever has the first query head stores them */
                scale_i32(m->ikv + c * HD, l->sk / g, f, HD); rope(cs, f, kr); scale_i32(m->ikv + 640 + c * HD, l->sv / g, vr, HD);
                if (h % 4 == 0) { memcpy(K + (size_t)m->pos * HD, kr, sizeof kr); memcpy(V + (size_t)m->pos * HD, vr, sizeof vr); }
            }
            scale_i32(s->a + h * HD, l->sq / g, f, HD); rope(cs, f, q); attend(q, K, V, kr, vr, T, s->w, m->att + h * HD);
        }
        pool_barrier(m->p); LAP(P_ATT);
        g = norm_quant(m->att, l->n_att, D, s->f, s->q, &sa); rows_dense(fmt, l->o[fmt], rb, o0, o1, s->q, sa, s->a); add_scaled(m->x, s->a, l->so / g, o0, o1);
        pool_barrier(m->p); LAP(P_O);
        g = norm_quant(m->x, l->n_post, D, s->f, s->q, &sa); LAP(P_NORM);
        /* gate and up: hidden = relu(gate)^2 * up */
        const __m512 sg = _mm512_set1_ps(l->sg / g), su = _mm512_set1_ps(l->su / g);
        if (m->skip) {
            const int n = gated_rows(fmt, l->gate[fmt], l->up[fmt], f0, f1, m->ahead, s->q, sa, s->list, s->a, s->b); s->n_up += n;
            memset(m->hid + f0, 0, (size_t)(f1 - f0) * 4);
            for (int i = 0; i < n; i += 16) {
                __mmask16 k = n - i >= 16 ? 0xFFFF : (__mmask16)((1u << (n - i)) - 1); __m512 a = _mm512_mul_ps(_mm512_cvtepi32_ps(LD(s->a + i)), sg);
                _mm512_mask_i32scatter_ps(m->hid, k, LD(s->list + i), _mm512_mul_ps(_mm512_mul_ps(a, a), _mm512_mul_ps(_mm512_cvtepi32_ps(LD(s->b + i)), su)), 4);
            }
            if (m->act_up) for (int i = 0; i < n; i++) m->act_up[li * F + s->list[i]]++;
        } else {
            s->n_up += f1 - f0; rows_dense(fmt, l->gate[fmt], rb, f0, f1, s->q, sa, s->a); rows_dense(fmt, l->up[fmt], rb, f0, f1, s->q, sa, s->b);
            for (int i = f0; i < f1; i += 16) { __m512 a = _mm512_max_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(LD(s->a + i)), sg), _mm512_setzero_ps()); _mm512_store_ps(m->hid + i, _mm512_mul_ps(_mm512_mul_ps(a, a), _mm512_mul_ps(_mm512_cvtepi32_ps(LD(s->b + i)), su))); }
        }
        for (int i = f0; i < f1; i += 64) m->ss[i / 64] = square_sum64(m->hid + i);
        pool_barrier(m->p); LAP(P_GATE_UP);
        /* norm and quantiser of the hidden layer, each thread on its own neurons */
        float ss = 0; for (int i = 0; i < F / 64; i++) ss += m->ss[i];
        const __m512 I = _mm512_set1_ps(1.0f / sqrtf(ss / (float)F + 1e-5f)); __m512 mx = _mm512_setzero_ps(); __m512i sum = _mm512_setzero_si512();
        for (int i = f0; i < f1; i += 16) { __m512 z = _mm512_mul_ps(_mm512_loadu_ps(l->n_ffn + i), _mm512_mul_ps(_mm512_load_ps(m->hid + i), I)); _mm512_store_ps(s->f + i, z); mx = _mm512_max_ps(mx, _mm512_abs_ps(z)); }
        s->mx = _mm512_reduce_max_ps(mx); pool_barrier(m->p);
        float top = 1e-5f; for (int t = 0; t < nth; t++) if (m->ts[t]->mx > top) top = m->ts[t]->mx;
        g = 127.0f / top; const __m512 G = _mm512_set1_ps(g);
        for (int i = f0; i < f1; i += 16) { __m512i z = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(s->f + i), G)); sum = _mm512_add_epi32(sum, z); _mm_store_si128((void *)(m->q8 + i), _mm512_cvtsepi32_epi8(z)); }
        s->sum = _mm512_reduce_add_epi32(sum);
        if (m->skip) {
            int n = 0; for (int i = f0; i < f1; i += 64) { __m512i z = LD(m->q8 + i); __mmask64 k = _mm512_test_epi8_mask(z, z); for (int j = 0; j < 64; j += 16) { __mmask16 k1 = (__mmask16)(k >> j); _mm512_storeu_si512(s->list + n, _mm512_maskz_compress_epi32(k1, _mm512_add_epi32(LD(IOTA), _mm512_set1_epi32(i + j)))); n += __builtin_popcount(k1); } }
            s->n_down += n; memset(s->acc, 0, sizeof s->acc); LAP(P_NORM);
            if (m->act_down) for (int i = 0; i < n; i++) m->act_down[li * F + s->list[i]]++;
            cols_list(fmt, l->down_col[fmt], s->list, 0, n, m->ahead, m->q8, s->acc);
        } else { s->n_down += f1 - f0; LAP(P_NORM); }
        pool_barrier(m->p); sa = 0; for (int t = 0; t < nth; t++) sa += m->ts[t]->sum;
        if (m->skip) cols_finish(fmt, m->acc, nth, sa, o0, o1, s->a); else rows_dense(fmt, l->down_row[fmt], rec_bytes(fmt, F), o0, o1, m->q8, sa, s->a);
        add_scaled(m->x, s->a, l->sd / g, o0, o1); pool_barrier(m->p); LAP(P_DOWN);
    }
}
/* One token through the body; leaves the normalised final state in m->h. */
static void body(model *m, int tok) {
    const uint16_t *e = m->E + (size_t)tok * D; for (int i = 0; i < D; i += 16) _mm512_store_ps(m->x + i, bf(e + i));
    pool_run(m->p, body_part, m); double t0 = now_s(); float ss = 0; for (int i = 0; i < D; i += 64) ss += square_sum64(m->x + i);
    const __m512 I = _mm512_set1_ps(1.0f / sqrtf(ss / (float)D + 1e-5f)); for (int i = 0; i < D; i += 16) _mm512_store_ps(m->h + i, _mm512_mul_ps(_mm512_loadu_ps(m->n_out + i), _mm512_mul_ps(_mm512_load_ps(m->x + i), I)));
    for (int t = 0; t < m->nth; t++) { m->n_up += m->ts[t]->n_up; m->n_down += m->ts[t]->n_down; m->ts[t]->n_up = m->ts[t]->n_down = 0; }
    m->pos++; m->n_tok++; m->t[P_NORM] += now_s() - t0;
}

/* ------------------------------------------------------------------ building */
typedef struct { model *m; int li, kind; const uint8_t *src; } build_job;
enum { K_Q, K_K, K_V, K_O, K_GATE, K_UP, K_DOWN };
static void unpack_row(const uint8_t *src, int out, int in, int r, int8_t *w) { int q = out / 4, s = 2 * (r / q); const uint8_t *p = src + (size_t)(r % q) * in; for (int j = 0; j < in; j++) w[j] = (int8_t)(((p[j] >> s) & 3) - 1); }
static void build(void *v, int tid, int nth) {
    build_job *b = v; layer *l = &b->m->L[b->li]; int k = b->kind, x, y;
    static const int outs[7] = {2560, 640, 640, 2560, F, F, 2560}; int out = outs[k], in = k == K_DOWN ? F : D, off = k == K_K ? 2560 : k == K_V ? 3200 : 0;
    int8_t *w = malloc(in), *u = malloc(in); split(out, 8, tid, nth, &x, &y); const int own = k == K_GATE || k == K_UP;
    for (int fmt = 0; fmt < 2; fmt++) {
        uint8_t *dst = k <= K_V ? l->qkv[fmt] : k == K_O ? l->o[fmt] : k == K_GATE ? l->gate[fmt] : k == K_UP ? l->up[fmt] : l->down_row[fmt]; int rb = rec_bytes(fmt, in);
        for (int r = x; r < y; r++) {
            unpack_row(b->src, out, in, own ? l->order[r] : r, w); if (k == K_DOWN) { for (int j = 0; j < in; j++) u[j] = w[l->order[j]]; }
            rec_pack(fmt, k == K_DOWN ? u : w, 1, in, dst + (size_t)(off + r) * rb);
        }
    }
    free(w); free(u);
    if (k == K_DOWN) {
        split(F, 8, tid, nth, &x, &y); int8_t *c = malloc(D);
        for (int j = x; j < y; j++) {
            for (int r = 0; r < D; r++) c[r] = (int8_t)(((b->src[(size_t)(r % 640) * F + l->order[j]] >> (2 * (r / 640))) & 3) - 1);
            for (int fmt = 0; fmt < 2; fmt++) rec_pack(fmt, c, 1, D, l->down_col[fmt] + (size_t)j * rec_bytes(fmt, D));
        }
        free(c);
    }
}
static void bf16_to_f32(const uint16_t *a, float *o, int n) { for (int i = 0; i < n; i++) { uint32_t u = (uint32_t)a[i] << 16; memcpy(o + i, &u, 4); } }

model *bn_new(int threads, int kv_cap) {
    ternary_init(); model *m = big_alloc(sizeof(model)); m->nth = threads; m->p = pool_new(threads); m->fmt = THREE; m->skip = 1; m->ahead = 12; m->kv_cap = kv_cap;
    for (int i = 0; i < threads; i++) { m->ts[i] = big_alloc(sizeof(scratch)); m->acc[i] = m->ts[i]->acc; }
    for (int i = 0; i < NL; i++) {
        layer *l = &m->L[i]; for (int j = 0; j < F; j++) l->order[j] = j;
        l->K = big_alloc((size_t)NKV * kv_cap * HD * 4); l->V = big_alloc((size_t)NKV * kv_cap * HD * 4);
        for (int f = 0; f < 2; f++) { int r = rec_bytes(f, D); l->qkv[f] = big_alloc((size_t)3840 * r); l->o[f] = big_alloc((size_t)D * r); l->gate[f] = big_alloc((size_t)F * r); l->up[f] = big_alloc((size_t)F * r); l->down_row[f] = big_alloc((size_t)D * rec_bytes(f, F)); l->down_col[f] = big_alloc((size_t)F * r); }
    }
    for (int p = 0; p < MAXT; p++) for (int j = 0; j < 64; j++) { float inv = 1.0f / powf(500000.0f, (float)(2 * j) / 128.0f), a = (float)p * inv; m->cs[p][j] = cosf(a); m->cs[p][64 + j] = sinf(a); }
    return m;
}
void bn_weight(model *m, int li, int kind, const uint8_t *src, float scale) {
    build_job b = {m, li, kind, src}; layer *l = &m->L[li]; pool_run(m->p, build, &b);
    float *s[7] = {&l->sq, &l->sk, &l->sv, &l->so, &l->sg, &l->su, &l->sd}; *s[kind] = scale;
}
/* Neuron order of a layer, to be set before its weights and norms are loaded. It changes the memory layout only. */
void bn_order(model *m, int li, const int *order) { memcpy(m->L[li].order, order, sizeof m->L[li].order); }
void bn_activity(model *m, uint32_t *up, uint32_t *down) { m->act_up = up; m->act_down = down; }
void bn_norm(model *m, int li, int kind, const uint16_t *g) {
    if (li < 0) { bf16_to_f32(g, m->n_out, D); return; }
    layer *l = &m->L[li]; if (kind < 3) { bf16_to_f32(g, kind == 0 ? l->n_in : kind == 1 ? l->n_att : l->n_post, D); return; }
    float f[F]; bf16_to_f32(g, f, F); for (int j = 0; j < F; j++) l->n_ffn[j] = f[l->order[j]];
}
void bn_embed(model *m, const uint16_t *E, int V) { uint16_t *e = big_alloc((size_t)V * D * 2); memcpy(e, E, (size_t)V * D * 2); m->E = e; m->V = V; }
void bn_head(model *m, head_ctx *h) { m->hd = h; }
pool *bn_pool(model *m) { return m->p; }
const uint16_t *bn_embed_ptr(model *m) { return m->E; }

/* ------------------------------------------------------------------ running */
void bn_mode(model *m, int fmt, int skip, int head_mode, int ahead) { m->fmt = fmt; m->skip = skip; m->head_mode = head_mode; m->ahead = ahead; }
void bn_reset(model *m) { m->pos = 0; memset(m->t, 0, sizeof m->t); m->n_up = m->n_down = m->n_tok = 0; }
void bn_stats(model *m, double *t, double *cnt) { memcpy(t, m->t, sizeof m->t); cnt[0] = (double)m->n_up; cnt[1] = (double)m->n_down; cnt[2] = (double)m->n_tok; }
/* Feed n given tokens; if states is not null, store each final state. */
void bn_feed(model *m, const int *tok, int n, float *states) { for (int i = 0; i < n; i++) { body(m, tok[i]); if (states) memcpy(states + (size_t)i * D, m->h, D * 4); } }
/* Greedy generation. The prompt is fed first; ms[i] is the wall time of generated token i (one body pass and one head decision). */
void bn_generate(model *m, const int *prompt, int np, int n, int *out, double *ms) {
    bn_reset(m); bn_feed(m, prompt, np - 1, 0); memset(m->t, 0, sizeof m->t); m->n_up = m->n_down = m->n_tok = 0;
    int tok = prompt[np - 1];
    for (int i = 0; i < n; i++) {
        double t = now_s(); body(m, tok); double t1 = now_s();
        tok = head_next(m->hd, m->p, m->h, m->head_mode); double t2 = now_s();
        m->t[P_HEAD] += t2 - t1; ms[i] = (t2 - t) * 1e3; out[i] = tok;
    }
}
