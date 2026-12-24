/* Vocabulary head with a probabilistic bound: the argmax from about half a bit per weight, wrong with a very small chance. README.md has the outline of the proof.
 *
 * Every row e_j and the query h go through one linear change of coordinates that leaves <e_j - mean, h> unchanged:
 *   query  q = P' F Gi h        row  X_j = P' F Gi^-T (e_j - mean)
 * Gi is a cheap fitted gauge (scalar plus rank k), F a fixed orthogonal mix of m blocks with fixed signs, P block-diagonal
 * with m independent Haar rotations of size s. P is private: it is drawn once and never depends on the queries.
 *
 * Stage 1 stores 6 bits for every g coordinates, an index into one 64-word codebook, for 64 rows side by side, so that
 *   one VPERMB scores one index of 64 rows. Together with two half-precision numbers per row it gives an upper bound.
 * Then come bit planes, row by row, for the rows still alive: each plane holds the signs of what is left of the row on the
 * next few hundred coordinates and tightens the estimate and the bound. A row leaves as soon as its bound falls short.
 * What survives every plane is scored with its BF16 row in float64.
 *
 * Bound. Let w be the vector a code stands for. The encoder makes <w_b, X_b> / |X_b|^2 the same in every block b, so
 *   <w, q> - <X_j, q> = sum_b |o_b| |q_b| xi_b,   o_b = part of w_b orthogonal to X_b,
 * and given the code each xi_b is one coordinate of an independent uniform point on a sphere in s-1 dimensions, which is
 * a mixture of Rademacher sums. The query tables are rounded with a private random offset per index and per coordinate, so
 * their errors are independent, dominated by Rademacher variables of one rounding step, and have mean zero but for the
 * offsets being cut off at 1 - 2^-12 (cert.py). That shifts a number by less than CUT steps, which is added to the estimates. The total is
 * below K times the root of the summed squares except with probability 4.4634 Q(K), Q the normal tail (Eaton, Pinelis).
 * What the encoder cannot equalise, and the rounding of P, is added with Cauchy-Schwarz. So is 1e-5 of the length of the query
 * for the arithmetic in single precision that rotates it: that is an allowance, 20 times what was measured, and not proved. */
#ifndef CERT_H
#define CERT_H
#include "engine.h"

static double exact_dot(const uint16_t *e, const float *h, int d);

enum { MAXP = 6 };
#define CUT 0x1p-12f                                        /* the most that cut-off offsets shift a rounded number on average, in steps */
typedef struct { int n, *row; float *est, *ub; } cert_list;   /* rows still alive with their estimate and upper bound */
typedef struct { cert_list l[2]; double z; int id; long exact; char pad[64]; } cert_part;
/* Radius factor of a query: 1 + D |p - 1/m| + sum_i W[i] v[i]. D is the largest unevenness of the error over the blocks, W[i]
 * the largest squared weight of table i (0 = stage 1, i = plane i) over the row's error, v[i] what rounding the table costs. */
typedef struct { _Atomic float D, W[MAXP + 1]; } cert_lim;
typedef struct { int lines, n; const int *perm; const float *du; uint8_t *rec; int8_t *q; float step; int sum; } cert_plane;
typedef struct {
    int V, d, s, m, g, ng, k, np, nblk; long blk;            /* ng = d/g indices per row; blk = bytes per 64-row block */
    float K1, K2, epsP;                                      /* tail factors of stage 1 and of the planes; rounding of P */
    const float *dg, *mix, *uc, *cb, *du; const uint16_t *U, *P; /* signs and scale, m x m, k, g x 32, offsets, k x d BF16, m x s x s FP16 */
    const double *mu; const uint16_t *E; uint8_t *S1; float hn[64]; /* hn: half squared norms of the words */
    cert_plane pl[MAXP]; cert_lim lim[MAXP + 1];
    /* one decision */
    const float *h; float *q, *y, *z, *f, *tk, *mx; uint8_t *tab; double muh;
    float delta, base, r[MAXP + 1]; int cur; _Alignas(64) _Atomic float thr; _Alignas(64) cert_part pt[64]; int cut[65];
    long bytes, n1, n2; int hint;                            /* hint: a row to score first, or -1 */
} cert;

INL __m512 bf(const uint16_t *p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const void *)p)), 16)); }
#define F16(x) _mm512_cvtph_ps(_mm256_loadu_si256((const void *)(x)))
#define PS(x) _mm512_loadu_ps(x)

/* ------------------------------------------------------------------ query side */
static void cert_gauge(void *v, int tid, int nth) {          /* first half of the rank-k term: t = uc * (U z) */
    cert *c = v; const int d = c->d; int a = c->k * tid / nth, b = c->k * (tid + 1) / nth;
    for (int r = a; r < b; r++) {
        __m512 s0 = _mm512_setzero_ps(), s1 = s0; const uint16_t *u = c->U + (size_t)r * d;
        for (int i = 0; i < d; i += 32) { s0 = _mm512_fmadd_ps(bf(u + i), PS(c->z + i), s0); s1 = _mm512_fmadd_ps(bf(u + i + 16), PS(c->z + i + 16), s1); }
        c->tk[r] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * c->uc[r];
    }
}
static void cert_mix(void *v, int tid, int nth) {            /* second half of the rank-k term, then the mix of blocks */
    cert *c = v; const int d = c->d, s = c->s, m = c->m, k = c->k; int a = s / 16 * tid / nth * 16, b = s / 16 * (tid + 1) / nth * 16;
    for (int i = a; i < b; i += 16) {
        __m512 x[64];
        for (int e = 0; e < m; e++) { __m512 t = PS(c->z + e * s + i); const uint16_t *u = c->U + e * s + i; for (int r = 0; r < k; r++) t = _mm512_fmadd_ps(_mm512_set1_ps(c->tk[r]), bf(u + (size_t)r * d), t); x[e] = t; }
        for (int o = 0; o < m; o++) { __m512 t = _mm512_setzero_ps(); for (int e = 0; e < m; e++) t = _mm512_fmadd_ps(_mm512_set1_ps(c->mix[o * m + e]), x[e], t); _mm512_storeu_ps(c->y + o * s + i, t); }
    }
}
static void cert_rotate(void *v, int tid, int nth) {         /* q_b = sum_i y_b[i] P_b[i][:], then the unscaled table entries */
    cert *c = v; const int s = c->s, g = c->g; int a = c->m * tid / nth, b = c->m * (tid + 1) / nth;
    for (int j = a; j < b; j++) {
        const float *y = c->y + j * s; float *q = c->q + j * s; const uint16_t *P = c->P + (size_t)j * s * s;
        int o = 0;
        for (; o + 64 <= s; o += 64) {
            __m512 r[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int i = 0; i < s; i++) { __m512 t = _mm512_set1_ps(y[i]); const uint16_t *p = P + (size_t)i * s + o; for (int e = 0; e < 4; e++) r[e] = _mm512_fmadd_ps(t, F16(p + 16 * e), r[e]); }
            for (int e = 0; e < 4; e++) _mm512_storeu_ps(q + o + 16 * e, r[e]);
        }
        for (; o < s; o += 16) { __m512 r = _mm512_setzero_ps(); for (int i = 0; i < s; i++) r = _mm512_fmadd_ps(_mm512_set1_ps(y[i]), F16(P + (size_t)i * s + o), r); _mm512_storeu_ps(q + o, r); }
        for (int t = j * (s / g); t < (j + 1) * (s / g); t++) {
            __m512 u = _mm512_setzero_ps(), w = u; const float *x = c->q + t * g;
            for (int e = 0; e < g; e++) { __m512 z = _mm512_set1_ps(x[e]); u = _mm512_fmadd_ps(z, PS(c->cb + e * 32), u); w = _mm512_fmadd_ps(z, PS(c->cb + e * 32 + 16), w); }
            _mm512_storeu_ps(c->f + t * 32, u); _mm512_storeu_ps(c->f + t * 32 + 16, w); c->mx[t] = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(u), _mm512_abs_ps(w)));
        }
    }
}
static void cert_query(cert *c, pool *p) {
    const int d = c->d, s = c->s, m = c->m;
    for (int i = 0; i < d; i += 16) _mm512_storeu_ps(c->z + i, _mm512_mul_ps(PS(c->h + i), PS(c->dg + i)));
    __m512d mh = _mm512_setzero_pd(); for (int i = 0; i < d; i += 8) mh = _mm512_fmadd_pd(_mm512_loadu_pd(c->mu + i), _mm512_cvtps_pd(_mm256_loadu_ps(c->h + i)), mh);
    c->muh = _mm512_reduce_add_pd(mh);
    pool_run(p, cert_gauge, c); pool_run(p, cert_mix, c); pool_run(p, cert_rotate, c);
    /* |q| and how unevenly it is spread over the blocks */
    double tot = 0, n[64], pi = 0; __m512 am = _mm512_setzero_ps();
    for (int b = 0; b < m; b++) { __m512 a = _mm512_setzero_ps(); for (int i = 0; i < s; i += 16) { __m512 x = PS(c->q + b * s + i); a = _mm512_fmadd_ps(x, x, a); am = _mm512_max_ps(am, _mm512_abs_ps(x)); } n[b] = _mm512_reduce_add_ps(a); tot += n[b]; }
    for (int b = 0; b < m; b++) pi += (n[b] / tot - 1.0 / m) * (n[b] / tot - 1.0 / m);
    pi = sqrt(pi) * (1 + 1e-4);
    /* tables hold floor((max + v_i) / delta + offset), one offset per index, uniform in [0, 1) but cut off at 1 - CUT: too low by less than CUT steps on average */
    float rng = 0; double base = 0; for (int t = 0; t < c->ng; t++) { if (c->mx[t] > rng) rng = c->mx[t]; base -= c->mx[t]; }
    const __m512 iD = _mm512_set1_ps(127.0f / rng); c->delta = rng / 127.0f; c->base = (float)(base + (0.01 + c->ng * CUT) * c->delta);
    for (int t = 0; t < c->ng; t++) {
        const __m512 mx = _mm512_set1_ps(c->mx[t]), u = _mm512_set1_ps(c->du[t]);
        for (int k = 0; k < 2; k++) {
            __m512 a = PS(c->f + t * 32 + 16 * k);
            _mm_storeu_si128((void *)(c->tab + t * 64 + 16 * k), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_add_ps(mx, a), iD, u))));
            _mm_storeu_si128((void *)(c->tab + t * 64 + 32 + 16 * k), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(mx, a), iD, u))));
        }
    }
    const double qn = sqrt(tot) * (1 + 2.0 * c->epsP + 1e-5); double w[MAXP + 1]; w[0] = (double)c->ng * c->delta * c->delta / tot;
    /* 8-bit query in the bit order of every plane, rounded the same way */
    const float step = _mm512_reduce_max_ps(am) / 127.0f; const __m512 i2 = _mm512_set1_ps(1.0f / step);
    for (int j = 0; j < c->np; j++) {
        cert_plane *P = &c->pl[j]; __m512i su = _mm512_setzero_si512(); P->step = step; w[j + 1] = (double)P->n * step * step / tot;
        for (int i = 0; i < P->lines * 512; i += 16) {
            __m512i id = LD(P->perm + i); __mmask16 k = _mm512_cmpge_epi32_mask(id, _mm512_setzero_si512());
            __m512 x = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), k, id, c->q, 4); __m512i r = _mm512_maskz_cvt_roundps_epi32(k, _mm512_fmadd_ps(x, i2, PS(P->du + i)), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
            r = _mm512_min_epi32(r, _mm512_set1_epi32(127)); su = _mm512_add_epi32(su, r); _mm_storeu_si128((void *)(P->q + i), _mm512_cvtepi32_epi8(r));
        }
        P->sum = _mm512_reduce_add_epi32(su);
    }
    for (int j = 0; j <= c->np; j++) { double t = 1 + c->lim[j].D * pi; for (int i = 0; i <= j; i++) t += c->lim[j].W[i] * w[i]; c->r[j] = (float)(qn * sqrt(t)); }
}

/* ------------------------------------------------------------------ stage 1: 64 rows per block */
static void raise(cert *c, float x) { float t = atomic_load_explicit(&c->thr, memory_order_relaxed); while (x > t && !atomic_compare_exchange_weak(&c->thr, &t, x)) {} }
/* Score row j exactly, remember the best (lowest id on ties), lift the shared threshold. */
static void score_row(cert *c, cert_part *pt, int j) {
    double z = exact_dot(c->E + (size_t)j * c->d, c->h, c->d); pt->exact++;
    if (z > pt->z || (z == pt->z && j < pt->id)) { pt->z = z; pt->id = j; double t = z - c->muh; raise(c, (float)(t - fabs(t) * 1e-6 - 1e-6 * c->r[0])); }
}
static void cert_scan(void *v, int tid, int nth) {
    cert *c = v; cert_part *pt = &c->pt[tid]; const int ng = c->ng; cert_list *o = &pt->l[0]; int a = (int)((long)c->nblk * tid / nth), b = (int)((long)c->nblk * (tid + 1) / nth);
    const __m512i m3 = _mm512_set1_epi8(0x03), mF = _mm512_set1_epi8(0x0F), lo16 = _mm512_set1_epi32(0xFFFF), four = _mm512_set_epi32(60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0);
    const __m512 D = _mm512_set1_ps(c->delta), B = _mm512_set1_ps(c->base), R = _mm512_set1_ps(c->r[0]);
    float best = -INFINITY; int n = 0; pt->z = -INFINITY; pt->id = -1; pt->exact = 0;
    for (int k = a; k < b; k++) {
        const uint8_t *w = c->S1 + (size_t)k * c->blk, *t = c->tab; __m512i e0 = _mm512_setzero_si512(), e1 = e0, o0 = e0, o1 = e0;
        for (int i0 = 0; i0 < ng; i0 += 256) {
            __m512i s = _mm512_setzero_si512(), hi = s; const int i1 = i0 + 256 < ng ? i0 + 256 : ng;
            for (int i = i0; i < i1; i += 4, w += 192, t += 256) {
                _mm_prefetch((const char *)w + 3072, _MM_HINT_T0); _mm_prefetch((const char *)w + 3136, _MM_HINT_T0); _mm_prefetch((const char *)w + 3200, _MM_HINT_T0);
                __m512i x = LD(w), y = LD(w + 64), z = LD(w + 128);       /* three indices in the low 6 bits, the fourth in the tops */
                __m512i u = _mm512_ternarylogic_epi64(_mm512_srli_epi16(x, 6), _mm512_srli_epi16(y, 4), m3, 0xE4);
                u = _mm512_ternarylogic_epi64(u, _mm512_srli_epi16(z, 2), mF, 0xE4);
                __m512i v0 = _mm512_permutexvar_epi8(x, LD(t)), v1 = _mm512_permutexvar_epi8(y, LD(t + 64)), v2 = _mm512_permutexvar_epi8(z, LD(t + 128)), v3 = _mm512_permutexvar_epi8(u, LD(t + 192));
                s = _mm512_add_epi16(_mm512_add_epi16(s, v0), _mm512_add_epi16(v1, _mm512_add_epi16(v2, v3)));
                hi = _mm512_add_epi16(_mm512_add_epi16(hi, _mm512_srli_epi16(v0, 8)), _mm512_add_epi16(_mm512_srli_epi16(v1, 8), _mm512_add_epi16(_mm512_srli_epi16(v2, 8), _mm512_srli_epi16(v3, 8))));
            }
            __m512i lo = _mm512_sub_epi16(s, _mm512_slli_epi16(hi, 8));     /* even bytes in lo, odd bytes in hi */
            e0 = _mm512_add_epi32(e0, _mm512_and_si512(lo, lo16)); e1 = _mm512_add_epi32(e1, _mm512_srli_epi32(lo, 16));
            o0 = _mm512_add_epi32(o0, _mm512_and_si512(hi, lo16)); o1 = _mm512_add_epi32(o1, _mm512_srli_epi32(hi, 16));
        }
        const __m512i S[4] = {e0, o0, e1, o1};                              /* row 4l + r of the block sits in lane l of S[r] */
        for (int r = 0; r < 4; r++) {
            __m512 est = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_cvtepi32_ps(S[r]), D, B), F16(w + 32 * r)), ub = _mm512_fmadd_ps(R, F16(w + 128 + 32 * r), est);
            const __m512i id = _mm512_add_epi32(four, _mm512_set1_epi32(k * 64 + r));
            __mmask16 z = _mm512_cmp_ps_mask(est, _mm512_set1_ps(best), _CMP_GT_OQ);
            if (z) { best = _mm512_reduce_max_ps(est); int j = k * 64 + r + 4 * __builtin_ctz(_mm512_cmp_ps_mask(est, _mm512_set1_ps(best), _CMP_EQ_OQ)); if (j < c->V) score_row(c, pt, j); }
            z = _mm512_cmp_ps_mask(ub, _mm512_set1_ps(atomic_load_explicit(&c->thr, memory_order_relaxed)), _CMP_GE_OQ);
            if (z) { _mm512_storeu_si512(o->row + n, _mm512_maskz_compress_epi32(z, id)); _mm512_storeu_ps(o->est + n, _mm512_maskz_compress_ps(z, est)); _mm512_storeu_ps(o->ub + n, _mm512_maskz_compress_ps(z, ub)); n += __builtin_popcount(z); }
        }
    }
    o->n = n;
}
/* Drop what the current threshold already rules out, and the padding rows of the last block. */
static void cert_trim(void *v, int tid, int nth) {
    (void)nth; cert *c = v; cert_list *o = &c->pt[tid].l[c->cur & 1]; const __m512 T = _mm512_set1_ps(c->thr); int n = 0; const __m512i V = _mm512_set1_epi32(c->V);
    for (int i = 0; i < o->n; i += 16) {
        __mmask16 k = o->n - i >= 16 ? 0xFFFF : (__mmask16)((1u << (o->n - i)) - 1); __m512i id = LD(o->row + i); __m512 e = PS(o->est + i), u = PS(o->ub + i);
        k = _mm512_mask_cmp_ps_mask(k, u, T, _CMP_GE_OQ) & _mm512_cmplt_epi32_mask(id, V);
        _mm512_storeu_si512(o->row + n, _mm512_maskz_compress_epi32(k, id)); _mm512_storeu_ps(o->est + n, _mm512_maskz_compress_ps(k, e)); _mm512_storeu_ps(o->ub + n, _mm512_maskz_compress_ps(k, u)); n += __builtin_popcount(k);
    }
    o->n = n;
}
/* Even shares of the concatenated lists: calls BODY for rows x of list `in`. */
#define SHARE(BODY) do { \
        const int tot = c->cut[nth], a = (int)((long)tot * tid / nth), b = (int)((long)tot * (tid + 1) / nth); \
        for (int t = 0; t < nth; t++) { \
            const cert_list *in = &c->pt[t].l[c->cur & 1]; int x = a > c->cut[t] ? a - c->cut[t] : 0; const int x1 = (b < c->cut[t + 1] ? b : c->cut[t + 1]) - c->cut[t]; \
            for (; x < x1; x++) { BODY } } } while (0)
static void cert_bits(void *v, int tid, int nth) {
    cert *c = v; const cert_plane *P = &c->pl[c->cur]; cert_part *me = &c->pt[tid]; cert_list *o = &me->l[~c->cur & 1];
    const int rb = P->lines * 64, nw = P->lines * 8, far = 4096 / rb + 1; const float R = c->r[c->cur + 1], cut = P->n * CUT * P->step; const __m512i one = _mm512_set1_epi8(1); float best = -INFINITY; int n = 0;
    SHARE({
        if (x + far < in->n) { const char *f = (const char *)P->rec + (size_t)in->row[x + far] * rb; for (int l = 0; l < rb; l += 64) _mm_prefetch(f + l, _MM_HINT_T0); }
        const int j = in->row[x]; const uint64_t *w = (const uint64_t *)(P->rec + (size_t)j * rb); __m512i a0 = _mm512_setzero_si512(); __m512i a1 = a0; __m512i a2 = a0; __m512i a3 = a0; const int8_t *q = P->q;
        for (int l = 0; l < nw; l += 4, q += 256) {          /* word 0 is the header; its query bytes are zero */
            a0 = _mm512_dpbusd_epi32(a0, one, _mm512_maskz_loadu_epi8(w[l], q)); a1 = _mm512_dpbusd_epi32(a1, one, _mm512_maskz_loadu_epi8(w[l + 1], q + 64));
            a2 = _mm512_dpbusd_epi32(a2, one, _mm512_maskz_loadu_epi8(w[l + 2], q + 128)); a3 = _mm512_dpbusd_epi32(a3, one, _mm512_maskz_loadu_epi8(w[l + 3], q + 192));
        }
        float hd[4]; _mm_storeu_ps(hd, _mm_cvtph_ps(_mm_loadl_epi64((const void *)w)));
        const float t2 = (float)(2 * _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3))) - P->sum) * P->step;
        const float est = hd[0] * in->est[x] + hd[1] * t2 + fabsf(hd[1]) * cut; const float ub = est + hd[2] * R;
        if (est > best) { best = est; score_row(c, me, j); }
        o->row[n] = j; o->est[n] = est; o->ub[n] = ub; n += ub >= atomic_load_explicit(&c->thr, memory_order_relaxed);
    });
    o->n = n;
}
static void cert_exact(void *v, int tid, int nth) {
    cert *c = v; cert_part *me = &c->pt[tid];
    SHARE({
        if (x + 1 < in->n) { const char *f = (const char *)(c->E + (size_t)in->row[x + 1] * c->d); for (int l = 0; l < 1536; l += 64) _mm_prefetch(f + l, _MM_HINT_T0); }
        if (in->ub[x] >= atomic_load_explicit(&c->thr, memory_order_relaxed)) score_row(c, me, in->row[x]);
    });
}
static long cert_cut(cert *c, pool *p) { c->cut[0] = 0; for (int t = 0; t < p->n; t++) c->cut[t + 1] = c->cut[t] + c->pt[t].l[c->cur & 1].n; return c->cut[p->n]; }
static int cert_next(cert *c, pool *p, const float *h) {
    c->h = h; atomic_store(&c->thr, -INFINITY); c->cur = 0; cert_query(c, p); c->bytes = (long)c->nblk * c->blk + (long)c->m * c->s * c->s * 2 + (long)c->k * c->d * 2;
    if (c->hint >= 0) { cert_part x = {.z = -INFINITY}; score_row(c, &x, c->hint); }
    pool_run(p, cert_scan, c); pool_run(p, cert_trim, c); c->n1 = cert_cut(c, p);
    for (; c->cur < c->np; c->cur++, pool_run(p, cert_trim, c)) c->bytes += cert_cut(c, p) * c->pl[c->cur].lines * 64, pool_run(p, cert_bits, c);
    cert_cut(c, p); pool_run(p, cert_exact, c);
    int id = -1; double z = -INFINITY; c->n2 = 0; for (int t = 0; t < p->n; t++) { cert_part *q = &c->pt[t]; c->n2 += q->exact; if (q->id >= 0 && (q->z > z || (q->z == z && q->id < id))) { z = q->z; id = q->id; } }
    c->bytes += c->n2 * c->d * 2; return id;
}

/* ------------------------------------------------------------------ encoder */
typedef struct { cert *c; const float *X; int r0, n; double cs[64][MAXP + 1]; } enc_job;
static void up(_Atomic float *a, float x) { float t = atomic_load(a); while (x > t && !atomic_compare_exchange_weak(a, &t, x)) {} }
/* Radius of the estimator <w, q>: tail part, unequal blocks, rounding of P and arithmetic. Also returns the unevenness and
 * the mean squared error per block over s-1, the unit of the table roundings. */
static float radius(const cert *c, const float *w, const float *X, float K, float *uneven, float *unit, double *cos2) {
    double o[64], mean = 0, eq = 0, wn = 0, xn = 0, dt = 0; const int s = c->s, m = c->m;
    for (int b = 0; b < m; b++) {
        double wx = 0, ww = 0, xx = 0; for (int i = b * s; i < (b + 1) * s; i++) { wx += (double)w[i] * X[i]; ww += (double)w[i] * w[i]; xx += (double)X[i] * X[i]; }
        double k = xx > 0 ? wx / xx : 1; o[b] = ww - k * k * xx; if (o[b] < 0) o[b] = 0; mean += o[b] / m; eq += (k - 1) * (k - 1) * xx; wn += ww; xn += xx; dt += wx;
    }
    double u = 0; for (int b = 0; b < m; b++) u += (o[b] - mean) * (o[b] - mean);
    *uneven = mean > 0 ? (float)(sqrt(u) / mean * 1.0001) : 0; *cos2 = dt * dt / (wn * xn); *unit = (float)(mean / (s - 1));
    return (float)((K * sqrt(mean / (s - 1)) + sqrt(eq) + (c->epsP + 1e-5) * sqrt(wn)) * 1.00001);
}
/* Best word of each index of one block for the score lambda * <word, u> - |word|^2 / 2; returns <w, u>. */
static float pick(const cert *c, const float *p, int n, float lam, uint8_t *code) {
    const __m512 L = _mm512_set1_ps(lam); float T = 0;
    for (int t = 0; t < n; t++, p += 64) {
        __m512 v[4], mx = _mm512_set1_ps(-INFINITY); for (int e = 0; e < 4; e++) { v[e] = _mm512_fmsub_ps(L, PS(p + 16 * e), PS(c->hn + 16 * e)); mx = _mm512_max_ps(mx, v[e]); }
        mx = _mm512_set1_ps(_mm512_reduce_max_ps(mx)); int e = 0; __mmask16 k; while (!(k = _mm512_cmp_ps_mask(v[e], mx, _CMP_EQ_OQ))) e++;
        code[t] = (uint8_t)(16 * e + __builtin_ctz(k)); T += p[code[t]];
    }
    return T;
}
static uint16_t up16(float x) { return _cvtss_sh(x, _MM_FROUND_TO_POS_INF); }
static void encode(void *v, int tid, int nth) {
    enc_job *J = v; cert *c = J->c; const int d = c->d, s = c->s, m = c->m, g = c->g, ng = c->ng, nb = s / g; int a, b0; { int u = (J->n + 63) / 64; a = u * tid / nth * 64; b0 = u * (tid + 1) / nth * 64; if (b0 > J->n) b0 = J->n; }
    float *u = aligned_alloc(64, (size_t)d * 4), *w = aligned_alloc(64, (size_t)d * 4), *x1 = aligned_alloc(64, (size_t)d * 4), *p = aligned_alloc(64, (size_t)ng * 64 * 4), *r = aligned_alloc(64, (size_t)d * 4), *c2 = aligned_alloc(64, (size_t)d * 4);
    uint8_t *code = malloc(ng);
    for (int row = a; row < b0; row++) {
        const float *X = J->X + (size_t)row * d; const int id = J->r0 + row, bl = id / 64, ln = id % 64; uint8_t *B = c->S1 + (size_t)bl * c->blk;
        const int pos = 16 * (ln & 3) + ln / 4; uint16_t *mt = (uint16_t *)(B + (size_t)ng / 4 * 192);
        double N2 = 0; for (int i = 0; i < d; i++) N2 += (double)X[i] * X[i];
        const double sg = sqrt(N2 / d);
        if (!(N2 > 1e-20)) {                                 /* an empty row: estimate 0 and its whole norm as radius */
            mt[pos] = 0; mt[64 + pos] = up16((float)(sqrt(N2) * 1.001 + 1e-6)); uint16_t hd[4] = {0, 0, mt[64 + pos], 0};
            for (int j = 0; j < c->np; j++) memcpy(c->pl[j].rec + (size_t)id * c->pl[j].lines * 64, hd, 8);
            continue;
        }
        for (int i = 0; i < d; i++) u[i] = (float)(X[i] / sg);
        for (int t = 0; t < ng; t++) { __m512 q0 = _mm512_setzero_ps(), q1 = q0; for (int e = 0; e < g; e++) { __m512 z = _mm512_set1_ps(u[t * g + e]); q0 = _mm512_fmadd_ps(z, PS(c->cb + e * 32), q0); q1 = _mm512_fmadd_ps(z, PS(c->cb + e * 32 + 16), q1); }
            _mm512_storeu_ps(p + t * 64, q0); _mm512_storeu_ps(p + t * 64 + 16, q1); _mm512_storeu_ps(p + t * 64 + 32, _mm512_sub_ps(_mm512_setzero_ps(), q0)); _mm512_storeu_ps(p + t * 64 + 48, _mm512_sub_ps(_mm512_setzero_ps(), q1)); }
        /* stage 1: nearest words, then the same <w_b, u_b> / |u_b|^2 in every block */
        double U[64], T = 0; for (int b = 0; b < m; b++) { U[b] = 0; for (int i = b * s; i < (b + 1) * s; i++) U[b] += (double)u[i] * u[i]; T += pick(c, p + (size_t)b * nb * 64, nb, 1, code + b * nb); }
        const double kap = T / d;
        for (int b = 0; b < m; b++) {
            const float *pb = p + (size_t)b * nb * 64, goal = (float)(kap * U[b]); uint8_t *cb = code + b * nb; float lo = 0.2f, hi = 5, l = 1, Tb = 0;
            for (int it = 0; it < 12; it++) { Tb = pick(c, pb, nb, l, cb); if (Tb < goal) lo = l; else hi = l; l = sqrtf(lo * hi); }
            Tb = pick(c, pb, nb, l, cb);
            for (int it = 0; it < 4; it++) {                 /* swap one word at a time to land on the goal */
                static const float W[4] = {1, 4, 30, 300}; float need = goal - Tb, bc = W[it] * fabsf(need); int bt = -1, bi = 0;
                for (int t = 0; t < nb; t++) {
                    const float *pt = pb + t * 64, ps = pt[cb[t]], vs = l * ps - c->hn[cb[t]]; __m512 mn = _mm512_set1_ps(bc); int e0 = -1; __m512 C[4];
                    for (int e = 0; e < 4; e++) { __m512 q = PS(pt + 16 * e); C[e] = _mm512_fmadd_ps(_mm512_set1_ps(W[it]), _mm512_abs_ps(_mm512_sub_ps(_mm512_set1_ps(need + ps), q)), _mm512_sub_ps(_mm512_set1_ps(vs), _mm512_fmsub_ps(_mm512_set1_ps(l), q, PS(c->hn + 16 * e)))); if (_mm512_cmp_ps_mask(C[e], mn, _CMP_LT_OQ)) { mn = _mm512_set1_ps(_mm512_reduce_min_ps(C[e])); e0 = e; } }
                    if (e0 >= 0) { bc = _mm512_cvtss_f32(mn); bt = t; bi = 16 * e0 + __builtin_ctz(_mm512_cmp_ps_mask(C[e0], mn, _CMP_EQ_OQ)); }
                }
                if (bt < 0) continue;
                Tb += pb[bt * 64 + bi] - pb[bt * 64 + cb[bt]]; cb[bt] = (uint8_t)bi;
            }
        }
        for (int t = 0; t < ng; t++) for (int e = 0; e < g; e++) { float z = c->cb[e * 32 + (code[t] & 31)]; w[t * g + e] = code[t] < 32 ? z : -z; }
        uint16_t s1 = _cvtss_sh((float)(sg / kap), _MM_FROUND_TO_NEAREST_INT); const float f1 = _cvtsh_ss(s1); for (int i = 0; i < d; i++) x1[i] = w[i] * f1;
        float un, e2, wt[MAXP + 1] = {f1}; double cc; mt[pos] = s1; mt[64 + pos] = up16(radius(c, x1, X, c->K1, &un, &e2, &cc)); up(&c->lim[0].D, un); up(&c->lim[0].W[0], f1 * f1 / e2 * 1.0001f); J->cs[tid][0] += cc;
        for (int t = 0; t < ng; t += 4) { uint8_t *z = B + t / 4 * 192 + ln; unsigned q = code[t + 3]; z[0] = (uint8_t)(code[t] | (q & 3) << 6); z[64] = (uint8_t)(code[t + 1] | (q >> 2 & 3) << 6); z[128] = (uint8_t)(code[t + 2] | (q >> 4 & 3) << 6); }
        /* planes: signs of what is left on the plane's coordinates, again with the same projection in every block */
        for (int j = 0; j < c->np; j++) {
            const cert_plane *P = &c->pl[j]; const int nc = P->lines * 512; uint8_t *rec = P->rec + (size_t)id * P->lines * 64; memset(rec, 0, (size_t)P->lines * 64);
            double Q = 0, T1 = 0; for (int i = 0; i < d; i++) { w[i] = (float)(x1[i] / sg); Q += (double)w[i] * w[i]; T1 += (double)w[i] * u[i]; }
            const float gam = (float)(T1 / Q); double T2 = 0; memset(c2, 0, (size_t)d * 4);
            for (int i = 0; i < d; i++) r[i] = u[i] - gam * w[i];
            for (int i = 0; i < nc; i++) { int e = P->perm[i]; if (e >= 0) { c2[e] = r[e] >= 0 ? 1.0f : -1.0f; T2 += c2[e] * u[e]; } }
            const double k2 = T2 / d;
            for (int b = 0; b < m; b++) {
                const int i0 = b * s, i1 = i0 + s; const double goal = k2 * U[b]; double lo = -0.9, hi = 4, tau = 0, Tb = 0;
                for (int it = 0; it < 14; it++) {            /* bias the signs towards u until the block's projection fits */
                    __m512 S = _mm512_setzero_ps(), Z = _mm512_set1_ps((float)tau);
                    for (int i = i0; i < i1; i += 16) { __m512 ui = PS(u + i), y = _mm512_fmadd_ps(Z, ui, PS(r + i)), cz = _mm512_castsi512_ps(_mm512_or_si512(_mm512_and_si512(_mm512_castps_si512(y), _mm512_set1_epi32((int)0x80000000)), _mm512_castps_si512(_mm512_abs_ps(PS(c2 + i))))); _mm512_storeu_ps(c2 + i, cz); S = _mm512_fmadd_ps(cz, ui, S); }
                    Tb = _mm512_reduce_add_ps(S); if (Tb < goal) lo = tau; else hi = tau;
                    if (it < 13) tau = 0.5 * (lo + hi);
                }
                for (int it = 0; it < 4; it++) {             /* then flip single signs */
                    static const double W[4] = {1, 4, 30, 300}; double need = goal - Tb, bc = W[it] * fabs(need); int bi = -1;
                    for (int i = i0; i < i1; i++) if (c2[i] != 0) { double dl = -2.0 * c2[i] * u[i], y = c2[i] * (r[i] + tau * u[i]), co = (y > 0 ? 2 * y : 0) + W[it] * fabs(need - dl); if (co < bc) { bc = co; bi = i; } }
                    if (bi < 0) continue;
                    Tb -= 2.0 * c2[bi] * u[bi]; c2[bi] = -c2[bi];
                }
            }
            double R = 0, C = 0; T2 = 0; for (int i = 0; i < d; i++) { R += (double)w[i] * c2[i]; C += c2[i] * c2[i]; T2 += (double)c2[i] * u[i]; }
            const double ka = T1 / d, kb = T2 / d, det = Q * C - R * R; double al = (ka * C - kb * R) / det, be = (kb * Q - ka * R) / det, nn = al * ka + be * kb; al /= nn; be /= nn;
            uint16_t hd[4] = {_cvtss_sh((float)al, _MM_FROUND_TO_NEAREST_INT), _cvtss_sh((float)(be * sg), _MM_FROUND_TO_NEAREST_INT), 0, 0}; const float fa = _cvtsh_ss(hd[0]), fb = _cvtsh_ss(hd[1]);
            for (int i = 0; i < d; i++) x1[i] = fa * x1[i] + fb * c2[i];
            hd[2] = up16(radius(c, x1, X, c->K2, &un, &e2, &cc)); up(&c->lim[j + 1].D, un); J->cs[tid][j + 1] += cc; memcpy(rec, hd, 8);
            for (int i = 0; i <= j; i++) wt[i] *= fa;
            wt[j + 1] = fb; for (int i = 0; i <= j + 1; i++) up(&c->lim[j + 1].W[i], wt[i] * wt[i] / e2 * 1.0001f);
            for (int i = 64; i < nc; i++) if (P->perm[i] >= 0 && c2[P->perm[i]] > 0) rec[i / 8] |= (uint8_t)(1u << (i & 7));
        }
    }
    free(u); free(w); free(x1); free(p); free(r); free(c2); free(code);
}

/* lines[j] = 64-byte lines per row in plane j. perm: for every plane lines*512 coordinates, -1 where a bit is unused (the first
 * 64 bits are the header). du: offsets in [0, 1), ng of them for stage 1 and then one per plane bit. */
cert *cert_new(int V, int d, int s, int g, int k, int np, const int *lines, const uint16_t *E, const double *mu, const float *dg, const uint16_t *U, const float *uc, const float *mix, const uint16_t *P,
               const float *cb, const int *perm, const float *du, float K1, float K2, float epsP, int threads) {
    cert *c = big_alloc(sizeof *c); c->V = V; c->d = d; c->s = s; c->m = d / s; c->g = g; c->ng = d / g; c->k = k; c->np = np; c->nblk = (V + 63) / 64; c->blk = (long)c->ng / 4 * 192 + 256;
#define COPY(f, n) ({ size_t b_ = (size_t)(n) * sizeof *(f); void *q_ = big_alloc(b_); memcpy(q_, f, b_); q_; })
    c->mu = COPY(mu, d); c->dg = COPY(dg, d); c->U = COPY(U, (size_t)k * d); c->uc = COPY(uc, k); c->mix = COPY(mix, c->m * c->m); c->P = COPY(P, (size_t)c->m * s * s); c->cb = COPY(cb, g * 32); c->du = COPY(du, c->ng); du += c->ng;
    c->hint = -1; c->E = E; c->K1 = K1; c->K2 = K2; c->epsP = epsP; c->S1 = big_alloc((size_t)c->nblk * c->blk + 8192);
    for (int j = 0; j < np; j++) {
        cert_plane *L = &c->pl[j]; const int nc = lines[j] * 512; L->lines = lines[j]; L->perm = COPY(perm, nc); L->du = COPY(du, nc); perm += nc; du += nc;
        for (int i = 0; i < nc; i++) L->n += L->perm[i] >= 0;
        L->rec = big_alloc((size_t)V * lines[j] * 64 + 64); L->q = big_alloc((size_t)nc + 64);
    }
    for (int i = 0; i < 32; i++) { double n = 0; for (int e = 0; e < g; e++) n += (double)cb[e * 32 + i] * cb[e * 32 + i]; c->hn[i] = c->hn[i + 32] = (float)(n / 2); }
    float **fs[] = {&c->q, &c->y, &c->z, &c->tk, &c->mx}; for (int i = 0; i < 5; i++) *fs[i] = big_alloc((size_t)d * 4 + 4096);
    c->f = big_alloc((size_t)c->ng * 128); c->tab = big_alloc((size_t)c->ng * 64);
    for (int t = 0; t < threads; t++) for (int i = 0; i < 2; i++) { cert_list *o = &c->pt[t].l[i]; o->row = big_alloc((size_t)(V + 64) * 4); o->est = big_alloc((size_t)(V + 64) * 4); o->ub = big_alloc((size_t)(V + 64) * 4); }
    return c;
}
/* Encode n transformed rows starting at row r0 (a multiple of 64). cos2[j] = mean squared cosine after stage 1 and plane j. */
void cert_encode(cert *c, pool *p, const float *X, int r0, int n, double *cos2) {
    enc_job *J = aligned_alloc(64, (sizeof *J + 63) & ~(size_t)63); memset(J, 0, sizeof *J); J->c = c; J->X = X; J->r0 = r0; J->n = n; pool_run(p, encode, J);
    for (int j = 0; j <= c->np; j++) { cos2[j] = 0; for (int t = 0; t < p->n; t++) cos2[j] += J->cs[t][j] / n; }
    free(J);
}
/* Pointers into the rows' codes, to save and reload them: S1 first, then the planes, then the limits. */
long cert_blob(cert *c, int i, void **p) { if (i == 0) { *p = c->S1; return c->nblk * c->blk; } if (i <= c->np) { *p = c->pl[i - 1].rec; return (long)c->V * c->pl[i - 1].lines * 64; } if (i == c->np + 1) { *p = c->lim; return sizeof c->lim; } return 0; }
/* hints: one row per query that is likely to win, or 0. They change the work, never the answer. */
int cert_run(cert *c, pool *p, const float *H, int n, const int *hints, int *out, double *ms, double *info) {
    for (int i = 0; i < n; i++) { double t = now_s(); c->hint = hints ? hints[i] : -1; out[i] = cert_next(c, p, H + (size_t)i * c->d); ms[i] = (now_s() - t) * 1e3; info[3 * i] = (double)c->bytes; info[3 * i + 1] = (double)c->n1; info[3 * i + 2] = (double)c->n2; }
    c->hint = -1; return 0;
}
#endif
