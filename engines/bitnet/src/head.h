/* Vocabulary heads. Every mode but HEAD_INT8 returns the lowest-numbered argmax of the float64 product of the BF16 rows
 * with h. */
#ifndef HEAD_H
#define HEAD_H
#include "engine.h"
#include "cert.h"

enum { HEAD_DENSE = 0, HEAD_INT8 = 1, HEAD_CERT = 2 };

typedef struct {
    int V, d; const uint16_t *E; float nmax;                 /* BF16 rows and the largest row norm */
    int8_t *E8; float *s8; int32_t *off8;                    /* plain 8-bit head */
    float *score;                                            /* one FP32 score per row */
    /* one decision */
    const float *h; int8_t *q8; float sh; int mode;
    float best[64];
    long bytes;                                              /* bytes read by the last decision */
    cert *ct;
} head_ctx;

/* The reference score. Products of a BF16 and an FP32 number are exact in float64; the order of the sum is fixed. */
static double exact_dot(const uint16_t *e, const float *h, int d) {
    __m512d s0 = _mm512_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < d; i += 32) {
        __m512i u = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const void *)(e + i))), v = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const void *)(e + i + 16)));
        __m512 a = _mm512_castsi512_ps(_mm512_slli_epi32(u, 16)), b = _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
        s0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(a)), _mm512_cvtps_pd(_mm256_loadu_ps(h + i)), s0);
        s1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(a, 1)), _mm512_cvtps_pd(_mm256_loadu_ps(h + i + 8)), s1);
        s2 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(b)), _mm512_cvtps_pd(_mm256_loadu_ps(h + i + 16)), s2);
        s3 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(b, 1)), _mm512_cvtps_pd(_mm256_loadu_ps(h + i + 24)), s3);
    }
    return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
}

static void head_dense_part(void *v, int tid, int nth) {
    head_ctx *c = v; const int d = c->d; int a = (int)((long)c->V * tid / nth), b = (int)((long)c->V * (tid + 1) / nth); float best = -INFINITY;
    for (int r = a; r < b; r++) {
        const uint16_t *e = c->E + (size_t)r * d; __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int i = 0; i < d; i += 64)
            for (int k = 0; k < 4; k++) s[k] = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const void *)(e + i + 16 * k))), 16)), _mm512_loadu_ps(c->h + i + 16 * k), s[k]);
        float z = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
        c->score[r] = z; if (z > best) best = z;
    }
    c->best[tid] = best;
}
static void head_int8_part(void *v, int tid, int nth) {
    head_ctx *c = v; const int d = c->d; int a = (int)((long)c->V * tid / nth), b = (int)((long)c->V * (tid + 1) / nth); float best = -INFINITY;
    for (int r = a; r < b; r++) {
        const int8_t *e = c->E8 + (size_t)r * d; __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0; int i = 0;
        for (; i + 256 <= d; i += 256) {
            s0 = _mm512_dpbusd_epi32(s0, LD(c->q8 + i), LD(e + i)); s1 = _mm512_dpbusd_epi32(s1, LD(c->q8 + i + 64), LD(e + i + 64));
            s2 = _mm512_dpbusd_epi32(s2, LD(c->q8 + i + 128), LD(e + i + 128)); s3 = _mm512_dpbusd_epi32(s3, LD(c->q8 + i + 192), LD(e + i + 192));
        }
        for (; i < d; i += 64) s0 = _mm512_dpbusd_epi32(s0, LD(c->q8 + i), LD(e + i));
        float z = (float)(_mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3))) - c->off8[r]) * c->s8[r];
        c->score[r] = z; if (z > best) best = z;
    }
    c->best[tid] = best;
}
static float vec_norm(const float *h, int d) { double s = 0; for (int i = 0; i < d; i++) s += (double)h[i] * h[i]; return (float)sqrt(s); }

static int head_dense(head_ctx *c, pool *p, const float *h) {
    c->h = h; pool_run(p, head_dense_part, c); c->bytes = (long)c->V * c->d * 2;
    float best = -INFINITY; for (int t = 0; t < p->n; t++) if (c->best[t] > best) best = c->best[t];
    /* FP32 sum of d/64 fused steps and a short reduction: |error| < (d/64 + 8) 2^-24 |e||h|. Twice that on both sides. */
    float tol = 2.0f * (float)(c->d / 64 + 8) * 0x1p-23f * c->nmax * vec_norm(h, c->d); const __m512 lim = _mm512_set1_ps(best - tol);
    int id = -1; double z = -INFINITY;
    for (int r = 0; r < c->V; r += 16) {
        __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(c->score + r), lim, _CMP_GE_OQ);
        while (k) { int j = r + __builtin_ctz(k); k &= (__mmask16)(k - 1); if (j < c->V) { double x = exact_dot(c->E + (size_t)j * c->d, h, c->d); if (x > z) { z = x; id = j; } } }
    }
    return id;
}
static int head_int8(head_ctx *c, pool *p, const float *h) {
    float m = 0; for (int i = 0; i < c->d; i++) { float a = fabsf(h[i]); if (a > m) m = a; }
    __m512 g = _mm512_set1_ps(127.0f / m); for (int i = 0; i < c->d; i += 16) _mm_storeu_si128((void *)(c->q8 + i), _mm_xor_si128(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(h + i), g))), _mm_set1_epi8((char)128)));
    pool_run(p, head_int8_part, c); c->bytes = (long)c->V * (c->d + 8);
    float best = -INFINITY; for (int t = 0; t < p->n; t++) if (c->best[t] > best) best = c->best[t];
    for (int r = 0; r < c->V; r++) if (c->score[r] == best) return r;
    return -1;
}

head_ctx *head_new(const uint16_t *E, int V, int d) {
    head_ctx *c = calloc(1, sizeof *c); c->V = V; c->d = d; c->E = E; c->score = big_alloc((size_t)(V + 16) * 4); for (int i = V; i < V + 16; i++) c->score[i] = -INFINITY;
    c->q8 = aligned_alloc(64, (size_t)d + 64); double m = 0;
    for (int r = 0; r < V; r++) { double s = 0; for (int i = 0; i < d; i++) { uint32_t u = (uint32_t)E[(size_t)r * d + i] << 16; float f; memcpy(&f, &u, 4); s += (double)f * f; } if (s > m) m = s; }
    c->nmax = (float)(sqrt(m) * 1.000001); return c;
}
void head_build_int8(head_ctx *c) {
    int V = c->V, d = c->d; c->E8 = big_alloc((size_t)V * d); c->s8 = big_alloc((size_t)V * 4); c->off8 = big_alloc((size_t)V * 4);
    for (int r = 0; r < V; r++) {
        float m = 0, f[8192]; for (int i = 0; i < d; i++) { uint32_t u = (uint32_t)c->E[(size_t)r * d + i] << 16; memcpy(&f[i], &u, 4); if (fabsf(f[i]) > m) m = fabsf(f[i]); }
        int32_t s = 0; float g = m > 0 ? 127.0f / m : 0; for (int i = 0; i < d; i++) { int v = (int)lrintf(f[i] * g); c->E8[(size_t)r * d + i] = (int8_t)v; s += v; }
        c->s8[r] = m; c->off8[r] = 128 * s;
    }
}
long head_bytes(head_ctx *c) { return c->bytes; }

void head_set_cert(head_ctx *c, cert *t) { c->ct = t; }

static int head_next(head_ctx *c, pool *p, const float *h, int mode) { return mode == HEAD_INT8 ? head_int8(c, p, h) : mode == HEAD_CERT ? cert_next(c->ct, p, h) : head_dense(c, p, h); }
int head_run(head_ctx *c, pool *p, const float *H, int n, int mode, int *out, double *ms) {
    for (int i = 0; i < n; i++) { double t = now_s(); out[i] = head_next(c, p, H + (size_t)i * c->d, mode); if (ms) ms[i] = (now_s() - t) * 1e3; }
    return 0;
}
#endif
