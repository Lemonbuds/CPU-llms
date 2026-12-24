// serve_many: many requests in every pass of the single-request Glimmer engine, each with a context of any length.
//
// That engine (a copy of its sources is in engine/) takes up to 96 new positions a pass,
// all of ONE context. This file includes it unchanged and adds, in functions of its own:
//   - a range of slots for every request, in an address range of this file that the engine's key and value arrays are moved to,
//   - a pass whose rows belong to different requests, with attention per request,
//   - memory for the keys and values that a request takes chunk by chunk as it grows, and whole chunks of a prefix that
//     another request already has mapped a second time instead of computed or copied (the rest of such a prefix is copied),
//   - long contexts: a local layer (39 of the 52) looks back 2,048 positions, so its rows attend to that window only (the
//     same bits: what the engine adds for the positions before it is exact zeros) and its keys and values are given back
//     to the system once no request can see them. A position then costs 13.3 KB instead of 53.5 KB,
//   - documents (--doc): contexts that are read once, kept, and never continued. A job whose prompt starts with a whole
//     document maps its keys and values instead of computing them. --doc-cache keeps them on disk for the next run,
//   - contexts of 128K positions (--compact): the global layers keep keys and values as the engine's far.h does, 8 bits for
//     all but the newest slots, and the attention of all requests on a document goes over the document's slots in one go,
//   - a queue of jobs through a fixed number of requests, with the sampling rule of this directory (sampling_ref.h).
// Rows of a pass are independent of each other in that engine (integer sums in the matrices, attention summed in the order
// of the positions), so a job's output must not depend on what shares its passes. --slots 1 decodes every job alone and is
// the reference.
//
// build: build.sh
// usage: serve_many --weights DIR --jobs LIST --prompts PREFIX --out PREFIX --room-gb X [--slots 32] [--rows 64] [--kv-gb X]
//                   [--doc FILE]... [--doc-rows 64] [--doc-cache PREFIX] [--slot-cap N] [-n 240] [--seed 1] [--streamed -1]
//                   [--compact] [--doc-import DIR] [--overbook 1] [--disk-share 0.4] [--disk-gbs X] [--resident N] [--turn S] [--order list]
//                   [--chain 0] [--chain-p 0.6] [--chain-low 0.15]
//                   [--no-share] [--no-thin] [--no-window] [--stream-from 4096] [--first A --last B] [--engine-pass] [--engine-sweep | --alternate] [--lean-rows 32]
//   LIST     one job per line: TAG MODE [MOST [SEED]] (greedy or sample; MOST: the most tokens of its reply, default -n;
//            SEED: of this job's sampler, default --seed). The prompt is PREFIX.TAG.prompt, int32 token ids.
//   room-gb  what the process may take in all (weights, keys and values, work arrays); the engine plans the weights from
//            what the keys and values leave.
//   kv-gb    memory for the keys and values of all requests and documents together. Default: what the documents and the
//            first `slots` jobs need side by side. A job starts only when its whole length is certain to fit, so a smaller
//            value never fails, it only makes jobs wait. Requests with a common prefix share its memory, so more of them fit.
//   doc      token ids (int32) of a document. doc-rows: rows per pass while it is read. doc-cache: its keys and values are
//            written to PREFIX.<hash of the ids>.kv after reading and taken from there when that file exists (one set of
//            weights per prefix: the file does not know which weights made it).
//   --compact    for contexts beyond the window of the local layers: 8-bit units and a BF16 ring for the global layers (see
//            at struct Many). Every job must start with a document. The weights directory needs the engine's grids.bin.
//   --doc-import DIR  with --compact: the keys and values of the first --doc (and of every further --doc with the same file name, which
//            is then a second copy in memory, with the jobs on it shared out in turn) are taken from a context that the engine
//            saved with 8-bit units (gx_save, or engine/ long/renew_context), DIR/state.bin and so on, instead of
//            read. With --engine-pass the engine loads that context itself before every job (its local.bin must then have
//            the layout of this engine: an engine with the drafter writes a wider one).
//   --overbook F  with --compact: the requests get the share F of what `slots` jobs need at their full lengths (most replies end
//            earlier). A request then takes memory only if every running request can still reach its full length in some order
//            (the banker's rule), and sits a pass out otherwise: no job is ever stranded, and no bit of a reply changes.
//   --doc twice with the same file: two copies in memory (what two different documents of that length cost); the jobs on that
//            document go to the copies in turn, and each request reads its own copy.
//   --disk-share S  when the weights do not fit beside the keys and values, the driver chooses the matrices that every pass reads
//            from the disk (attention outputs, queries, gates, then down projections) and writes OUT.weights/index.txt for
//            the engine. With a disk that has time to spare it takes more of them, up to what the disk gives in S seconds,
//            and the memory goes to the unpacked form of the other weights. --disk-gbs X: the disk's speed, instead of measuring it.
//   --resident N  with --compact: at most N documents are in memory at a time. The others wait in their files (the file of --doc-cache, or
//            the saved context of --doc-import) and come in, in about a second, as soon as a document in memory has no job left and no
//            request running. Jobs start in the order of the list among the documents that are in memory. The keys and values, and with them
//            the weights that every pass reads from the disk, are planned for N documents, however many there are. No bit of a reply changes.
//   --turn S      with --resident: after S seconds in memory a document takes no new jobs while another one waits outside, and leaves
//            when its running requests have ended (one document at a time; the others in memory fill the free requests meanwhile).
//   --order drain  which job starts next. list (the default): the first of the list that can. drain: the one with the highest limit of tokens,
//            and with --resident first the jobs of the document that has been in memory longest. Then the requests that are left when the
//            jobs run out are short ones, and a document runs out of jobs while the other ones in memory still have some, so that the
//            next document comes in beside a full one: passes stay full for longer (in a replay of the recorded six-document runs a
//            quarter of the passes had 16 rows or fewer with list, a tenth with drain). No bit of a reply depends on the order.
//   --chain K     with --compact: copied drafts. A request that is generating may get up to K more rows in a pass, for the tokens that followed
//            the most recent earlier place in its document or its own text where the last tokens stood (at least 3 of them, the longest such
//            place). A row whose token turns out to be the one that the model writes is a token gained; the first row that is not, and
//            the rows after it, are dropped, and their positions are computed again. No bit of a reply changes. Rows are taken best first by
//            the chance that they count (0.5, 0.7 or 0.88 for the first row after 3, 4 to 5 or more matching tokens, times 0.88 for each
//            further row; measured on the replies of this directory's document jobs). What a row costs decides how many are taken: the rows
//            2 to 16 of a pass cost 6 ms each, a 17th row 90 ms and the rows after it 14 ms each, a 33rd row 250 ms. So a pass of up to
//            16 rows is filled to 16 with rows whose chance is at least --chain-low (0.15), a pass of 17 to 32 rows to 32 with rows whose
//            chance is at least --chain-p (0.6), and a pass never grows into the next 16 for their sake, unless it would wait for the
//            disk: a pass that ends before the disk has brought its weights takes rows up to the width that needs as long as the disk
//            (the time of the passes that waited, against the row costs above scaled to the speed of this run's passes).
//   slot-cap positions per request (default: the longest job or document, at least 576).
//   stream-from  a prefix of at least this many slots (default 4096; 0: never) goes through attend_shared() in the global
//            layers: the document of the requests that map one, a request's own slots otherwise. Any value gives the same output.
//   --no-thin    keeps the keys and values of local layers outside the window. --no-window: local layers attend to all
//            positions as the engine does (and nothing is given back). Both must give the same output as without them.
//   --engine-pass  with --slots 1: every pass goes through the engine's own gx_forward instead of the pass of this file.
//            Its output must equal that of --slots 1 without it: the check that this file's copy of the pass is faithful.
//   --engine-sweep  the engine's own sweep in every pass, instead of lean.h's step for passes of 17 to --lean-rows rows (same bits).
//   --alternate     every other pass with the engine's sweep, the rest with lean.h's: times both inside one run.
//   Writes OUT.TAG.tokens (prompt and reply, int32) and OUT.TAG.fp: for every generated token a hash of the 64 best
//   logits and their ids, and the two best of them (24 bytes, as spec_tree writes for whole rows). OUT.passes: one line a pass
//   (seconds since the start, rows, rows that give logits, ms, thread 0's ms in the 16 parts of the engine's clock, tokens that the pass gave).
#include "sampling_ref.h"
#include <fstream>
#include <sstream>
#include <climits>
#include <sys/stat.h>
#include "engine.cpp"
#include "lean.h"
#ifndef FAR_HELP                                                        // far.h from the engine's commit 2d1b640 on: threads share its work, an odd number of rows is as fast as an even one
#define FAR_HELP 0
#endif
#ifndef ONE_SCRATCH                                                     // engine.cpp from 4273c62 on: attend() keeps scores and weights in one array
#define ONE_SCRATCH 0
#endif

struct Fp { uint64_t hash; int32_t top1; float l1; int32_t top2; float l2; };
static_assert(sizeof(Fp) == 24, "one record is 24 bytes");
static Fp fingerprint(const int *id, const float *z) {                  // the raw products of the head, before the soft cap
    Fp f = {0x9E3779B97F4A7C15ull, id[0], z[0], id[1], z[1]};
    for (int i = 0; i < TOP; i++) {
        uint32_t u; memcpy(&u, z + i, 4);
        f.hash = (f.hash ^ u) * 0x100000001B3ull; f.hash ^= f.hash >> 29;
        f.hash = (f.hash ^ (uint32_t)id[i]) * 0x100000001B3ull; f.hash ^= f.hash >> 29;
    }
    return f;
}

// ---- attention over a long prefix -------------------------------------------------------------------------------------------------
// The engine's attend() scores all slots of one request for 32 queries and keeps the scores: 4 bytes a slot and query, written and read
// three times. With 33,000 slots that is far more memory traffic than the keys and values themselves, and every request that has the
// same document in front reads the document's keys and values again.
//
// attend_shared() gives every query the same numbers, bit for bit, and reads the first P slots once for all queries of a thread: in
// three passes over their keys (the largest score; the sum of the weights; the weights times the values), each of which scores a block of
// 32 slots for 32 queries on AMX and uses the scores at once. Nothing is kept per slot of the prefix. What attend() computes for a query is
//     m = max of its scores,   v[j] = exp((s[j] - m) / sqrt(128)) or 0 below -50,   z = 1 / (v summed in 16 lanes, slot j in lane j % 16),
//     out = sum over blocks of 32 slots, in their order, of the AMX product of BF16(v[j] * z) with the values,
// and none of that depends on which queries share a tile or on where the scores were in between. The slots of a request after the
// prefix (its own text and the rows of the pass) are few: their scores are kept as in attend(), every sum goes on over them in the same
// order, and their values are added with the engine's weigh(), which is its one-query form of a block of the AMX product.
enum { LQ = MAX_POS / 2 * 16, LPIECE = 16, LTAIL = 1024, LTS = LTAIL + 32, LWS = 64 * LPIECE + 64 };     // queries of a thread in one pass; blocks in a piece of the third pass; slots of a request after the prefix; row strides of its scores (floats) and of a piece's weights (bytes)
struct Tail { KV c; int base, n; };                                    // one request: its keys and values, its first new slot and the slot after its last, as attend() takes them
struct Shared {                                                         // work arrays of one thread, for attend_shared()
    float *q, *sb, *m, *z, *top, *sum, *acc, *s; uint16_t *qb, *w, *wb; int *of, *slot, *end; uint64_t (*see)[2]; float **to;
    void make() {
        const auto get = [](size_t n) { void *p = aligned_alloc(4096, (n + 4095) & ~(size_t)4095); if (!p) die("no memory"); memset(p, 0, n); return p; };
        q = (float *)get((size_t)LQ * HD * 4); sb = (float *)get(4096); m = (float *)get((LQ + 32) * 4); z = (float *)get((LQ + 32) * 4); top = (float *)get((LQ + 32) * 64); sum = (float *)get((LQ + 32) * 64);
        acc = (float *)get((size_t)(LQ / 32) * 16 * 1024); s = (float *)get((size_t)(LQ + 32) * LTS * 4); qb = (uint16_t *)get((size_t)(LQ + 32) * HD * 2); w = (uint16_t *)get((size_t)(LQ + 32) * LTS * 2); wb = (uint16_t *)get(32 * LWS);
        of = (int *)get(LQ * 4); slot = (int *)get((size_t)LQ * (MAX_POS + 32) * 4); end = (int *)get(LQ * 4); see = (uint64_t (*)[2])get(LQ * 16); to = (float **)get(LQ * sizeof(float *));
    }
    static size_t bytes() { return (size_t)LQ * (HD * 6 + LTS * 6 + (MAX_POS + 32) * 4 + 700) + (1 << 20); }
};
// nq queries (rows of HD floats). Query i belongs to tail[of[i]] (the queries of a tail are neighbours) and sees the slots below that tail's base and
// base + j for the set bits j of see[i]. The first P slots, a multiple of 32 and at most base & ~31 for every tail, are the same memory for all: `pre`.
static void attend_shared(const KV &pre, int P, const Tail *tail, const float *q, int nq, const int *of, const uint64_t (*see)[2], float *const *to, const Shared &L) {
    const int NB = (nq + 31) / 32; const float none = -1e30f; const __m512 k = _mm512_set1_ps(1.f / sqrtf((float)HD)), cut = _mm512_set1_ps(-50.f);
    memset(L.qb, 0, (size_t)NB * 32 * HD * 2);
    for (int i = 0; i < nq; i++) for (int j = 0; j < HD; j += 32) _mm512_store_si512(L.qb + (size_t)i * HD + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(q + i * HD + j + 16), _mm512_loadu_ps(q + i * HD + j)));
    // 32 slots of the prefix from slot p against the 32 queries of batch b: L.sb[query][slot]. The keys of the next block are asked for meanwhile.
    const auto scores = [&](int p, int b, bool both, bool ahead) {
        const uint16_t *const k0 = k_at(pre, p), *const k1 = k0 + K16, *const qa = L.qb + (size_t)32 * b * HD, *const qc = qa + 16 * HD;
        if (ahead && p + 32 < P) { const char *x = (const char *)k_at(pre, p + 32); for (int o = 0; o < 4 * K16; o += 64) _mm_prefetch(x + o, _MM_HINT_T0); }
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int j = 0; j < 4; j++) {
            _tile_loadd(4, qa + 32 * j, HD * 2); _tile_loadd(6, k0 + 512 * j, 64); _tile_loadd(7, k1 + 512 * j, 64);
            _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7);
            if (both) { _tile_loadd(5, qc + 32 * j, HD * 2); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
        }
        _tile_stored(0, L.sb, 128); _tile_stored(1, L.sb + 16, 128);
        if (both) { _tile_stored(2, L.sb + 512, 128); _tile_stored(3, L.sb + 528, 128); }
    };
    const auto weight = [&](const float *s, __m512 m) { const __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(s), m), k); return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, cut, _CMP_GT_OQ), exp512(x)); };      // of 16 slots, before it is scaled
    // 1. the largest score of every query in the prefix
    for (int i = 0; i < NB * 32; i++) _mm512_store_ps(L.top + 16 * i, _mm512_set1_ps(none)), _mm512_store_ps(L.sum + 16 * i, _mm512_setzero_ps());
    for (int p = 0; p < P; p += 32) for (int b = 0; b < NB; b++) {
        const int n = std::min(32, nq - 32 * b); scores(p, b, n > 16, !b);
        for (int x = 0; x < n; x++) { float *t = L.top + 16 * (32 * b + x); _mm512_store_ps(t, _mm512_max_ps(_mm512_max_ps(_mm512_load_ps(t), _mm512_load_ps(L.sb + 32 * x)), _mm512_load_ps(L.sb + 32 * x + 16))); }
    }
    // The slots after the prefix, tail by tail as attend() has them: scores, the rows of the pass that a query sees moved up behind the tail's base, the rest masked.
    for (int i0 = 0, i1; i0 < nq; i0 = i1) {
        for (i1 = i0; i1 < nq && of[i1] == of[i0];) i1++;
        const Tail &T = tail[of[i0]]; const int n32 = (T.n + 31) & ~31, whole = T.base & ~31;
        for (int a = i0; a < i1; a += 32) {
            const int n = std::min(32, i1 - a); alignas(64) uint16_t qq[32][HD]; memset(qq, 0, sizeof qq); memcpy(qq, L.qb + (size_t)a * HD, (size_t)n * HD * 2);
            for (int p = P; p < n32; p += 32) {
                const uint16_t *const k0 = k_at(T.c, p), *const k1 = k0 + K16; float *const s = L.s + (size_t)a * LTS + (p - P);
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (int j = 0; j < 4; j++) {
                    _tile_loadd(4, qq[0] + 32 * j, HD * 2); _tile_loadd(6, k0 + 512 * j, 64); _tile_loadd(7, k1 + 512 * j, 64);
                    _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7);
                    if (n > 16) { _tile_loadd(5, qq[16] + 32 * j, HD * 2); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
                }
                _tile_stored(0, s, LTS * 4); _tile_stored(1, s + 16, LTS * 4);                 // rows beyond this tail's queries belong to later tails, which write them after this
                if (n > 16) { _tile_stored(2, s + 16 * LTS, LTS * 4); _tile_stored(3, s + 16 * LTS + 16, LTS * 4); }
            }
        }
        for (int i = i0; i < i1; i++) {
            float *const s = L.s + (size_t)i * LTS - P; int *const slot = L.slot + (size_t)i * (MAX_POS + 32) - whole, e = T.base;      // both by slot number
            for (int j = whole; j < T.base; j++) slot[j] = j;
            for (int u = 0; u < 2; u++) for (uint64_t b = see[i][u]; b; b &= b - 1, e++) { const int a = T.base + 64 * u + __builtin_ctzll(b); slot[e] = a; s[e] = s[a]; }
            L.end[i] = e; const int e32 = (e + 31) & ~31; for (int j = e; j < n32; j++) s[j] = none;
            __m512 top = _mm512_load_ps(L.top + 16 * i); for (int j = P; j < e32; j += 16) top = _mm512_max_ps(top, _mm512_loadu_ps(s + j));
            L.m[i] = _mm512_reduce_max_ps(top);
        }
    }
    // 2. the sum of the weights: the prefix, then the tail, where the weights are kept and scaled
    for (int p = 0; p < P; p += 32) for (int b = 0; b < NB; b++) {
        const int n = std::min(32, nq - 32 * b); scores(p, b, n > 16, !b);
        for (int x = 0; x < n; x++) { const int i = 32 * b + x; const __m512 m = _mm512_set1_ps(L.m[i]), v0 = weight(L.sb + 32 * x, m), v1 = weight(L.sb + 32 * x + 16, m); _mm512_store_ps(L.sum + 16 * i, _mm512_add_ps(_mm512_add_ps(_mm512_load_ps(L.sum + 16 * i), v0), v1)); }
    }
    for (int i = 0; i < nq; i++) {
        float *const s = L.s + (size_t)i * LTS - P; uint16_t *const w = L.w + (size_t)i * LTS - P; const int e32 = (L.end[i] + 31) & ~31; const __m512 m = _mm512_set1_ps(L.m[i]); __m512 sum = _mm512_load_ps(L.sum + 16 * i);
        for (int j = P; j < e32; j += 16) { const __m512 v = weight(s + j, m); _mm512_storeu_ps(s + j, v); sum = _mm512_add_ps(sum, v); }
        L.z[i] = 1.f / _mm512_reduce_add_ps(sum); const __m512 z = _mm512_set1_ps(L.z[i]);
        for (int j = P; j < e32; j += 32) _mm512_storeu_si512(w + j, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_loadu_ps(s + j + 16), z), _mm512_mul_ps(_mm512_loadu_ps(s + j), z)));
    }
    // 3. weights times values over the prefix, a piece of LPIECE blocks at a time: its weights for one batch, then its four groups of 32 dims, whose sums wait in L.acc between the pieces
    for (int p0 = 0; p0 < P; p0 += 32 * LPIECE) {
        const int nb = std::min((int)LPIECE, (P - p0) / 32);
        for (int b = 0; b < NB; b++) {
            const int n = std::min(32, nq - 32 * b); const bool both = n > 16;
            for (int g = 0; g < nb; g++) {
                const int p = p0 + 32 * g; scores(p, b, both, !b);
                if (!b) { const char *x = (const char *)v_at(pre, p); for (int o = 0; o < 32 * V2; o += 64) _mm_prefetch(x + o, _MM_HINT_T1); }
                for (int x = 0; x < 32; x++) {
                    __m512i r = _mm512_setzero_si512();
                    if (x < n) { const int i = 32 * b + x; const __m512 m = _mm512_set1_ps(L.m[i]), z = _mm512_set1_ps(L.z[i]); r = (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(weight(L.sb + 32 * x + 16, m), z), _mm512_mul_ps(weight(L.sb + 32 * x, m), z)); }
                    _mm512_store_si512((char *)L.wb + (size_t)x * LWS + 64 * g, r);
                }
            }
            for (int d = 0; d < 4; d++) {
                float *const A = L.acc + ((size_t)b * 4 + d) * 1024;
                if (p0) { _tile_loadd(0, A, 64); _tile_loadd(1, A + 256, 64); _tile_loadd(2, A + 512, 64); _tile_loadd(3, A + 768, 64); } else { _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3); }
                for (int g = 0; g < nb; g++) {
                    const uint16_t *const v = v_at(pre, p0 + 32 * g) + 64 * d;
                    _tile_loadd(4, (char *)L.wb + 64 * g, LWS); _tile_loadd(6, v, V2 * 2); _tile_loadd(7, v + 32, V2 * 2);
                    _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7);
                    if (both) { _tile_loadd(5, (char *)L.wb + 16 * LWS + 64 * g, LWS); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
                }
                _tile_stored(0, A, 64); _tile_stored(1, A + 256, 64); _tile_stored(2, A + 512, 64); _tile_stored(3, A + 768, 64);
            }
        }
    }
    // The sums of a query go on over the blocks of its tail: whole blocks of the request's own slots, then the block with the rows of the pass.
    for (int i = 0; i < nq; i++) {
        const Tail &T = tail[of[i]]; const int whole = T.base & ~31, x = i % 32; const float *const A = L.acc + (size_t)(i / 32) * 4096 + 512 * (x / 16) + 16 * (x % 16); alignas(64) float out[HD]; int same[32];
        const uint16_t *const w = L.w + (size_t)i * LTS - P; const int *const slot = L.slot + (size_t)i * (MAX_POS + 32) - whole;
        for (int d = 0; d < 4; d++) memcpy(out + 32 * d, A + 1024 * d, 64), memcpy(out + 32 * d + 16, A + 1024 * d + 256, 64);
        for (int p = P; p < whole; p += 32) { for (int y = 0; y < 32; y++) same[y] = p + y; weigh(T.c, w + p, same, 32, out); }
        for (int p = whole; p < L.end[i]; p += 32) weigh(T.c, w + p, slot + p, std::min(32, L.end[i] - p), out);
        memcpy(to[i], out, HD * 4);
    }
}

// ---- the engine with several requests -----------------------------------------------------------------------------------------
// Request r owns the slots [r * cap_r, (r + 1) * cap_r) of every key and value array of this file; its position p is slot
// r * cap_r + p. cap_r is a multiple of 32, so a request starts at a chunk of 32 slots and the engine's code for one context
// works on it. The engine's own arrays for one context stay small and are not used (but with --engine-pass, which uses only them).
//
// BF16 keys and values: the 32 slots of all heads of all layers lie together (a chunk, 1.7 MB; the local layers first), one chunk
// after the other, so a chunk of a request is a range of whole pages. Those pages come from a file in memory: a request maps a
// chunk of the file when it first writes to it, and a chunk whose 32 positions another request has already computed for the
// same tokens is mapped a second time, read-only. Unmapped slots cannot be touched at all.
// A chunk of the file is whole (all layers, FULLB bytes) while a request that maps it can still see its positions from a
// local layer, and thin (the global layers, THINB bytes) after that: the pages of its local layers go back to the system.
//
// --compact: the global layers keep their keys and values as the engine's far.h does for a long context, a chunk of the file has
// the local layers only, and a thin chunk has nothing. Of a context the slots before its `border`, a multiple of 512, are in 8
// bits with one grid per dimension and head, in units of 64 slots; the slots from there on are in BF16 in a ring. Both come from
// a second file in memory, where every request has a range for each head. A document is read as the engine reads a context:
// every 512 positions its oldest BF16 slots become 8-bit units and its grids grow coarser when a number does not fit. A request
// that starts with a document uses the document's units, grids and whole BF16 units where they are; its own ring holds the slots
// of the unit in which the document ends and its own slots, and nothing of it ever moves to 8 bits. So the numbers of a request
// are those of the engine reading document and request as one context, up to the position where that context's next 512 slots
// would move to 8 bits; from there on the request here keeps the finer BF16 slots.
// `used` counts the bytes of all chunks, units and ring slots and never passes `budget`.
struct DocHead { char magic[8]; int32_t n, first_whole, layers, window, compact, border, ring; uint64_t chunk, whole, local; };
struct Imported { std::string dir; int n = 0, ring = 0, cap = 0, border = 0, fresh = 0; size_t stride = 0; };      // a context saved by the engine (gx_save, or engine/ renew_context): 8-bit units and a BF16 ring of `fresh` slots for the global layers, a ring of local chunks `stride` bytes apart
struct Many {
    Engine &e; const int R, cap_r; std::vector<int> n_ctx;              // n_ctx: committed positions of every request
    bool engine_pass = false; const bool thin, windowed; const int compact;      // engine_pass: one request, and the engine's own pass on its own memory instead of the one below: a check of this file. compact: 8-bit units for the old slots of the global layers
    ::Sweep *sw = lean::sweep;                                          // the sweep of the passes: lean.h's for 17 to 32 rows (same bits as the engine's), or the engine's own
    // the pass: rows of one request are neighbours and in the order of their positions
    int n_runs = 0, run_req[MAX_POS], run_first[MAX_POS], run_len[MAX_POS], row_req[MAX_POS];
    size_t CB = 0; const int CR; const size_t budget; size_t used = 0, peak = 0, FULLB = 0, LOCALB = 0, THINB = 0, CRUN = 0; char *base = 0, *cbase = 0; int files = 0, fd = -1, cfd = -1, stride = 0, WIN = 0, GH = 0;
#if ONE_SCRATCH
    float *scratch[T];
#else
    Scratch scratch[T];
#endif
    std::vector<int> place, gnum;                                       // of a layer: where its two heads are in a chunk (-1: not there), and its number among the global layers (-1: local)
    // chunk[r][j]: chunk of the file behind slots 32 j .. 32 j + 31 of request r, or -1. needs[r][j]: r can still see it from a local layer. Of a chunk
    // of the file: ref, how many requests map it; live, how many of them need it whole. low[r]: chunks of r below it are settled.
    // Compact: fc[r * GH + g] is the engine's cache of global head g of request r: its units (a document's for a request that took one), its
    // ring, its grids. border[r]: slots before it are in units. Units of 64 slots count for a request: ufar[r] 8-bit ones of its own, and the
    // ring's from nfirst[r] to nend[r].
    // Attention over a long prefix. via[r]: the document whose first via_len[r] slots request r maps (compact: uses), or -1. Runs of a pass with the same
    // prefix memory form a group; a request without a document is a group of its own, with its own slots up to the last whole chunk as the prefix
    // (compact: up to its border). Compact: group_pre is the first unit that is not the same for all rows of the group, and grow lists a group's rows.
    std::vector<far_::Cache> fc; std::vector<int> border, ufar, nfirst, nend; int ring = 0; size_t UB = 0, UFAR = 0, UNEAR = 0; int group_at[MAX_POS + 1], grow[MAX_POS];
    Shared shr[T]; std::vector<int> via, via_len; std::vector<uint8_t> is_doc; int stream_from = 4096, n_groups = 0, run_group[MAX_POS], group_src[MAX_POS], group_pre[MAX_POS];
    std::vector<int> spare, ref, live, low; std::vector<uint8_t> whole; std::vector<std::vector<int>> chunk; std::vector<std::vector<uint8_t>> needs;
    static void *nothing(void *at, size_t n) { void *p = mmap(at, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | (at ? MAP_FIXED : 0), -1, 0); if (p == MAP_FAILED) die("mmap"); return p; }
    // What keys and values take, known before the engine is made. Of a chunk of 32 slots: its bytes in the file with all layers and with the global
    // layers only, those of its local layers, the distance of two chunks. Compact, of 64 slots of all global heads: in 8-bit units, and in the ring.
    struct Sizes { size_t full, thin, local, step, ufar, unear; int gh; };
    static Sizes sizes(int layers, int compact) {
        int nl = 0; for (int l = 0; l < layers; l++) nl += l % 4 != 3;
        const size_t LAYER = 4 * 64 * HD;                                   // a layer in a chunk: two heads, keys and values
        Sizes s; s.local = nl * LAYER; s.thin = compact ? 0 : (layers - nl) * LAYER; s.full = s.local + s.thin; s.step = s.full + 2 * 32 * HD; s.gh = 2 * (layers - nl);      // step: not a multiple of 128 KB, so the chunks of a head spread over the sets of the L2 cache
        s.ufar = compact ? (size_t)s.gh * far_::UNIT : 0; s.unear = 2 * s.ufar;
        return s;
    }
    static int ring_least() { return (far_::FAR + 2 * MAX_POS + 63) & ~63; }      // the engine's ring: what a context needs that moves 512 slots to 8 bits at a time
    Many(Engine &e_, int R_, int cap_r_, size_t budget_, bool thin_, bool windowed_, int compact_, bool engine_pass_, int ring_) : e(e_), R(R_), cap_r(cap_r_), n_ctx(R_, 0), engine_pass(engine_pass_), thin(thin_), windowed(windowed_), compact(compact_), CR(cap_r_ / 32), budget(budget_) {
        const Sizes z = sizes(e.layers, compact); FULLB = z.full; THINB = z.thin; LOCALB = z.local; CB = z.step; UFAR = z.ufar; UNEAR = z.unear; GH = z.gh;
        int nl = 0, ng = 0; place.assign(e.layers, -1); gnum.assign(e.layers, -1);
        for (int l = 0; l < e.layers; l++) if (e.L[l].local) place[l] = nl++; else gnum[l] = ng++;
        if (!compact) for (int l = 0; l < e.layers; l++) if (!e.L[l].local) place[l] = nl + gnum[l];
        if ((size_t)nl * 4 * 64 * HD != LOCALB || 2 * ng != GH || CB % 4096 || (bool)compact != e.compact) die("the engine has other layers or another compact format than this file expects");
        WIN = (e.window + 31 + MAX_POS + 31) / 32 + 1;                       // WIN: chunks that the window of a request and the rows of one pass can reach
        via.assign(R, -1); via_len.assign(R, 0); is_doc.assign(R, 0); low.assign(R, 0); border.assign(R, 0); ufar.assign(R, 0); nfirst.assign(R, 0); nend.assign(R, 0);
        if (engine_pass) return;
        files = compact ? R * CR + 64 : (int)(budget / THINB) + 2 * R + 64; fd = memfd_create("keys and values", 0); if (fd < 0 || ftruncate(fd, (off_t)files * CB)) die("cannot make the file for keys and values");
        base = (char *)nothing(0, (size_t)R * CR * CB);
        ref.assign(files, 0); live.assign(files, 0); whole.assign(files, 0); chunk.assign(R, std::vector<int>(CR, -1)); needs.assign(R, std::vector<uint8_t>(CR, 0)); for (int f = files - 1; f >= 0; f--) spare.push_back(f);
        if (compact) {                                                   // every request has its own range of the compact file for each head, mapped where the range is in the file: units, then the ring's keys and values
            ring = ring_; if (ring % 64 || ring < ring_least()) die("bad ring");
            UB = Engine::pages((size_t)(cap_r / 64 + 1) * far_::UNIT); CRUN = UB + (size_t)ring / 64 * 2 * far_::UNIT; const size_t all = (size_t)R * GH * CRUN;
            cfd = memfd_create("compact keys and values", 0); if (cfd < 0 || ftruncate(cfd, (off_t)all)) die("cannot make the file for compact keys and values");
            cbase = (char *)mmap(0, all, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, cfd, 0); if (cbase == MAP_FAILED) die("mmap");
            fc.resize((size_t)R * GH); for (int r = 0; r < R; r++) fresh_caches(r);
        }
        // Work arrays of the attention: one row per query, `stride` slots apart. Not a multiple of 1,024: the rows must not fall on the same lines of the first-level cache.
        // With compact global layers only the window of a local layer goes through them.
        stride = row_stride(compact && windowed ? std::min(cap_r, e.window + 32 + MAX_POS + 32) : cap_r);
#if ONE_SCRATCH
        for (int t = 0; t < T; t++) { scratch[t] = (float *)huge((size_t)32 * stride * 4); if (!compact) shr[t].make(); }
#else
        for (int t = 0; t < T; t++) { scratch[t].s = (float *)huge((size_t)32 * stride * 4); scratch[t].w = (uint16_t *)((char *)huge((size_t)32 * stride * 2 + 4096) + 192); if (!compact) shr[t].make(); }
#endif
    }
    static int row_stride(int cap_r) { const int s = cap_r + 32; return s % 1024 ? s : s + 32; }
    KV kv(int l, int head, int r) const { uint16_t *const k = (uint16_t *)base + (size_t)r * CR * (CB / 2) + (size_t)(2 * place[l] + head) * 64 * HD; return {k, k + 32 * HD, CB / 2, CR}; }
    uint8_t *crun(int r, int g) const { return (uint8_t *)cbase + ((size_t)r * GH + g) * CRUN; }       // compact memory of request r, global head g
    uint8_t *ring_keys(int r, int g, int u) const { return crun(r, g) + UB + (size_t)(u % (ring / 64)) * far_::UNIT; }      // of ring unit u: [HD][64] BF16
    uint8_t *ring_values(int r, int g, int u) const { return ring_keys(r, g, u) + (size_t)ring / 64 * far_::UNIT; }      // [64][HD] BF16
    far_::Cache &far(int r, int g) { return fc[(size_t)r * GH + g]; }
    const far_::Cache &far(int r, int g) const { return fc[(size_t)r * GH + g]; }
    void fresh_caches(int r) {                                          // the caches of a request that has nothing: its own units and ring, the grids that a new context starts with
        for (int l = 0; l < e.layers; l++) if (gnum[l] >= 0) for (int h = 0; h < 2; h++) {
            const int g = 2 * gnum[l] + h; far_::Cache &c = far(r, g); c.units = (int8_t *)crun(r, g); c.keys = (uint16_t *)(crun(r, g) + UB); c.values = c.keys + (size_t)ring * HD; c.ring = ring; c.grid = e.L[l].start[h];
        }
    }
    static void near_copy(const far_::Cache &s, const far_::Cache &d, int slot) {      // a BF16 slot of one ring into another
        const int a = slot % s.ring, b = slot % d.ring; const uint16_t *p = s.keys + (size_t)(a / far_::SLOTS) * far_::HALF + a % far_::SLOTS; uint16_t *q = d.keys + (size_t)(b / far_::SLOTS) * far_::HALF + b % far_::SLOTS;
        for (int i = 0; i < HD; i++, p += far_::SLOTS, q += far_::SLOTS) *q = *p;
        memcpy(d.values + (size_t)b * HD, s.values + (size_t)a * HD, 2 * HD);
    }
    char *at(int r, int j) const { return base + ((size_t)r * CR + j) * CB; }
    int mapped(int r) const { int n = 0; for (int f : chunk[r]) n += f >= 0; return n; }
    int keep_of(int n) const { return thin && n >= e.window ? ((n - e.window + 1) & ~31) / 32 : 0; }       // the first chunk that a request with n positions can still see from a local layer
    void punch(int f, size_t from, size_t n) { if (n && fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)f * CB + from, n)) die("cannot free a part of the keys and values"); }
    void make_thin(int f) { punch(f, 0, LOCALB); whole[f] = 0; used -= LOCALB; }
    void take(size_t n) { if (used + n > budget) die("the keys and values do not fit --kv-gb"); used += n; peak = std::max(peak, used); }
    int fresh(bool all) {                                               // a chunk of the file that nobody has
        if (spare.empty()) die("the keys and values do not fit --kv-gb");
        take(all ? FULLB : THINB); const int f = spare.back(); spare.pop_back(); whole[f] = all; return f;
    }
    void put(int r, int j, int f, int prot) { if (mmap(at(r, j), CB, prot, MAP_SHARED | MAP_FIXED, fd, (off_t)f * CB) == MAP_FAILED) die("mmap"); chunk[r][j] = f; ref[f]++; }
    void ngrow(int r, int u1) { if (u1 > nend[r]) { take((size_t)(u1 - std::max(nend[r], nfirst[r])) * UNEAR); nend[r] = u1; } }      // the ring of request r holds slots up to unit u1 of 64
    // A context of its own (a document while it is read) moves its oldest 512 BF16 slots to 8 bits whenever it has 512 behind its border, as the engine does after a pass.
    long coarser = 0; int coarse_at = 0;                                // times that a head's grid grew coarser while a document was read, and the last position at which one did
    void age(int r) {
        for (; border[r] + far_::FAR <= n_ctx[r]; border[r] += far_::FAR) {
            used -= (size_t)far_::BLOCK * UNEAR; take((size_t)far_::BLOCK * UFAR); ufar[r] += far_::BLOCK;
            for (int g = 0; g < GH; g++) {
                if (far_::age(far(r, g), border[r])) coarser++, coarse_at = border[r] + far_::FAR;      // its grid grew coarser and all its older slots were rounded again
                for (int u = nfirst[r]; u < nfirst[r] + far_::BLOCK; u++) for (uint8_t *x : {ring_keys(r, g, u), ring_values(r, g, u)})      // the ring gives the memory of these slots back
                    if (fallocate(cfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)(x - (uint8_t *)cbase), far_::UNIT)) die("cannot free slots of a ring");
            }
            nfirst[r] += far_::BLOCK;
        }
    }
    void own(int r, int j) {                                            // memory of its own for slots that request r is going to write
        if (engine_pass) return;
        if (compact) ngrow(r, j / 2 + 1);
        if (chunk[r][j] >= 0) return;
        put(r, j, fresh(true), PROT_READ | PROT_WRITE); needs[r][j] = 1; live[chunk[r][j]]++;
#ifdef MADV_POPULATE_WRITE
        madvise(at(r, j), FULLB, MADV_POPULATE_WRITE);                 // pages now, not in the middle of a pass; a kernel without it faults them in
#endif
    }
    void let_go(int r, int j) {                                         // request r no longer maps its chunk j (the caller maps something else there)
        const int f = chunk[r][j]; chunk[r][j] = -1; if (needs[r][j]) needs[r][j] = 0, live[f]--;
        if (!--ref[f]) { punch(f, 0, CB); used -= whole[f] ? FULLB : THINB; whole[f] = 0; spare.push_back(f); }
        else if (thin && !live[f] && whole[f]) make_thin(f);
    }
    // After the positions of request r have changed: chunks that fell out of its window are thin once no other request needs them either.
    void settle(int r) {
        if (engine_pass) return;
        const int k = keep_of(n_ctx[r]);
        for (int j = low[r]; j < k; j++) if (needs[r][j]) { const int f = chunk[r][j]; needs[r][j] = 0; if (!--live[f] && whole[f]) make_thin(f); }
        low[r] = std::max(low[r], k);
    }
    // Can positions [from, to) of request `src` become those of another request? Its window at `to` must still be whole in `src`.
    // Compact: a document gives all of itself to a request that has nothing yet (its units stay where they are), and a request that took a document
    // gives slots of its own ring, those after the document, to a request that took the same document (the caller sees to that).
    bool can_give(int src, int from, int to) const {
        if (compact && (is_doc[src] ? from || to != n_ctx[src] : via[src] < 0 || from < n_ctx[via[src]])) return false;
        for (int j = std::max(keep_of(to), from / 32); j <= (to - 1) / 32; j++) if (chunk[src][j] < 0 || !whole[chunk[src][j]]) return false;
        return true;
    }

    // The engine's three loops over the pieces of a step (Engine::products, swiglu and vocabulary, the last without its sums over the vocabulary),
    // copied so that the sweep can be chosen.
    static void products(Many &S, int t, const Acts &in, int rows, float *y) { Engine &e = S.e; while (const Piece *p = e.queue.take(t)) { const int n = p->a->w.groups; S.sw(SYMBOLS, p->a->w, p->first, p->strips, n == in.groups ? in : in.part(p->a->from, n), rows, y + p->at + 16 * p->first, p->ldy); } }
    static void swiglu(Many &S, int t, const Acts &in, int rows, const Acts &to) {
        Engine &e = S.e; alignas(64) float y[MAX_POS][512], h[256];
        while (const Piece *p = e.queue.take(t)) {
            const int c = p->at + p->first * 8, n = p->strips / 2; const bool whole = p->shared < 0; float *const parts = whole ? 0 : e.H + (size_t)p->shared * MAX_POS * 256;
            S.sw(SYMBOLS, p->a->w, p->first, p->strips, in, rows, y[0], 512);
            for (int m = 0; m < rows; m++) {
                float *o = whole ? h : parts + m * 256 + c % 256;
                for (int s = 0; s < n; s++) { const __m512 g = _mm512_load_ps(y[m] + 32 * s); _mm512_storeu_ps(o + 16 * s, _mm512_mul_ps(_mm512_mul_ps(g, sigmoid512(g)), _mm512_load_ps(y[m] + 32 * s + 16))); }
                if (whole) quantize(h, to, m, c / 256);
            }
            if (!whole && e.queue.done[p->shared].fetch_add(1, std::memory_order_acq_rel) == 3) for (int m = 0; m < rows; m++) quantize(parts + m * 256, to, m, c / 256);
        }
    }
    static void vocabulary(Many &S, int t, const Acts &in, int rows, int k) {
        Engine &e = S.e; enum { WORDS = 512 }; alignas(64) static thread_local float y[MAX_POS * WORDS];
        for (int m = 0; m < rows; m++) e.best[t][m].reset(k), e.mass[t][m] = 0;
        while (const Piece *p = e.queue.take(t)) {
            const int first = 16 * p->first, n = 16 * p->strips; S.sw(SYMBOLS, e.head.w, p->first, p->strips, in, rows, y, WORDS);
            for (int m = 0; m < rows; m++) e.best[t][m].add(y + m * WORDS, first, n);
        }
        for (int m = 0; m < rows; m++) e.best[t][m].shrink();
    }
    // One pass, the body of every thread. Engine::target with the request of a row in three places: where its key and value go,
    // which keys and values it attends to, and from where its mask of earlier rows of the pass counts.
    // The engine gives the 8 query heads of thread t to that thread, so both threads of a key and value head read the whole
    // context. With many requests that is most of what attention costs, so here the two threads share the rows instead: one
    // takes the even rows of the pass with all 16 query heads, the other the odd rows, and a request with one row is read once.
    // In a local layer the engine's attention is called for the slots from the chunk of the window's first position on: it
    // scores every slot it is given and then masks those before the window, which makes their weights exact zeros, and a sum
    // that starts with exact zeros is the sum without them. The chunks stay where they are in the blocks of 32 slots, so every
    // sum has the same terms in the same order.
    static void pass(Many &S, int t) {
        Engine &e = S.e; const int M = e.M; enum { LY = 8704 };
        if (!t) e.mark = now();
        for (int m = t; m < M; m += T) e.embed_row(e.tok[m], e.X + (size_t)m * D, true), e.set_turn(m, e.pos[m]);
        e.bar(t); e.squares_part(t, 0, e.X, M); e.bar(t); e.tick(t, 0);
        for (int l = 0; l < e.layers; l++) {
            const Layer &a = e.L[l];
            e.norm_quant(t, e.X, M, a.n1, 1, 1e-5f, e.A, 0); e.bar(t, a.in); e.tick(t, 1);
            products(S, t, e.A, M, e.Y);                                // q 0..4095, gate 4096..8191, k 8192.., v 8448..8703
            if (a.own_gate) { e.bar(t, a.gate); products(S, t, e.A, M, e.Y); }
            e.tick(t, 2); e.bar(t); e.tick(t, 3);
            if (t % 2 == 0) for (int m = 0; m < M; m++) {
                float *k = e.Y + (size_t)m * LY + 8192 + HD * (t / 2); Engine::head_norm(k, 1, 0);
                if (a.local) e.rope(k, m);
                if (S.compact && !a.local) far_::put(S.far(S.row_req[m], 2 * S.gnum[l] + t / 2), e.pos[m], k, k + 256); else kv_put(S.kv(l, t / 2, S.row_req[m]), e.pos[m], k, k + 256);
            }
            e.bar(t);
            {
                alignas(64) float q[32][HD], o[32][HD]; int w[32]; uint64_t s[32][2]; float *to[32]; int n = 0; const int head = t / 2, side = t % 2;
                const auto place = [&](int m, int h) { return e.Z + ((size_t)(2 * head + h / 8) * MAX_POS * 8 + m * 8 + h % 8) * HD; };      // of query head h of row m: where the engine's thread 2 head + h / 8 would put it
                if (S.compact && !a.local) {
                    // The engine's far_heads() for the rows of many requests. A group is the rows whose requests use the same units: those of
                    // one document. As there, the two threads of a key and value head each take all queries of up to 16 rows, over one half of
                    // the units, and each finishes 8 of the 16 query heads; the BF16 slots come first, in the order of the slots: the units of
                    // the document's ring that are whole (the same for every row), then for each request the units of its own ring, for its
                    // own rows only. far.h gives a query the same numbers in any company, so a row gets what it gets alone.
                    enum { AT_ONCE = far_::MAX_Q / 16, SLOTS = far_::SLOTS, STEP = far_::BLOCK };
                    float *const Q = e.lq[t], *const P = e.lo_[t]; far_::Work &W = *e.work[t]; const far_::Work *const both[2] = {e.work[2 * head], e.work[2 * head + 1]}; const int gh = 2 * S.gnum[l] + head;
                    for (int g = 0; g < S.n_groups; g++) {
                        const int src = S.group_src[g], common = S.group_pre[g], units = S.border[src] / SLOTS, half = units / STEP / 2 * STEP, nrows = S.group_at[g + 1] - S.group_at[g];
                        const far_::Cache &cs = S.far(src, gh); const int *const rows = S.grow + S.group_at[g];
                        for (int m0 = 0; m0 < nrows; m0 += AT_ONCE) {
                            // far.h is slow when the queries are not a multiple of 32: its 16 filler queries then take the exact path for every slot
                            // (0.66 s a pass at 127K). So an odd number of rows gets its last row a second time, whose results are dropped.
                            const int n = std::min((int)AT_ONCE, nrows - m0), w = FAR_HELP ? n : n + (n & 1), i0 = 8 * side * w, i1 = i0 + 8 * w; uint64_t bits[AT_ONCE];      // (far.h has it right since 2d1b640)
                            for (int i = 0; i < 16 * w; i++) { float *const x = Q + (size_t)i * HD; memcpy(x, e.Y + (size_t)rows[m0 + std::min(i % w, n - 1)] * LY + (16 * head + i / w) * HD, HD * 4); Engine::head_norm(x, 3.87f, 0); }
                            far_::queries(W, cs.grid, Q, 16 * w);
                            for (int i = 0; i < w; i++) bits[i] = ~0ull;
                            for (int u = units; u < common; u++) far_::near(W, cs, u, bits, w, i0, i1);
                            for (int a0 = 0, a1; a0 < n; a0 = a1) {                // rows a0 .. a1 - 1 of the call are of one request: a row sees the slots up to its own position
                                const int r = S.row_req[rows[m0 + a0]]; a1 = a0 + 1; while (a1 < n && S.row_req[rows[m0 + a1]] == r) a1++;
                                const far_::Cache &c = S.far(r, gh);
                                for (int u = common; u * SLOTS <= e.pos[rows[m0 + a1 - 1]]; u++) {
                                    for (int i = 0; i < w; i++) { const int p = i >= a0 && i < a1 ? e.pos[rows[m0 + i]] - u * SLOTS : -1; bits[i] = p < 0 ? 0 : p >= SLOTS - 1 ? ~0ull : (2ull << p) - 1; }
                                    for (int h = 8 * side; h < 8 * side + 8; h++) far_::near(W, c, u, bits, w, h * w + a0, h * w + a1);
                                }
                            }
#if FAR_HELP                                                            // a thread that is done takes over queries of the one with the most work left
                            { far_::Share sh = far_::begin(W, cs.units, side ? 0 : half, side ? half : units - half); do far_::run(W, sh, [&](far_::Share &x, float pace) { e.help.between(t, x, pace); }), e.help.close(t); while (e.help.take(t, sh)); }
                            e.bar(t);
#else
                            far_::far(W, cs.units, side ? 0 : half, side ? half : units - half); e.bar(t);
#endif
                            far_::finish(cs.grid, both, 2, P, i0, i1);
                            for (int i = i0; i < i1; i++) if (i % w < n) memcpy(place(rows[m0 + i % w], i / w), P + (size_t)i * HD, HD * 4);
                            if (m0 + n < nrows || g + 1 < S.n_groups) e.bar(t);      // the other thread of the head has read this one's sums before the next queries clear them
                        }
                    }
                } else for (int u = 0; u < S.n_runs; u++) {
                    if (!a.local && S.run_group[u] >= 0) continue;     // with its group, below
                    const int r = S.run_req[u], m0 = S.run_first[u], len = S.run_len[u], first = S.n_ctx[r], j0 = (m0 ^ side) & 1, mine = (len - j0 + 1) / 2;
                    const int skip = a.local && S.windowed ? std::max(0, first - e.window + 1) & ~31 : 0; const KV c = S.kv(l, head, r);
                    for (int i = 0; i < 16 * mine; i++) {
                        const int h = i / mine, j = j0 + 2 * (i % mine), m = m0 + j; memcpy(q[n], e.Y + (size_t)m * LY + (16 * head + h) * HD, HD * 4); Engine::head_norm(q[n], 3.87f, 0);
                        if (a.local) e.rope(q[n], m);
                        w[n] = a.local ? std::max(0, e.pos[m] - e.window + 1) : 0; to[n] = place(m, h);
                        s[n][0] = j >= 63 ? ~0ull : (2ull << j) - 1; s[n][1] = j < 64 ? 0 : (2ull << (j - 64)) - 1;          // rows 0 .. j of its request
#if ONE_SCRATCH
                        if (++n == 32 || i == 16 * mine - 1) { attend(c, skip, first, first + len, q[0], n, w, s, o[0], S.scratch[t], S.stride, i < 32); for (int z = 0; z < n; z++) memcpy(to[z], o[z], HD * 4); n = 0; }      // the first call for these keys and values asks for them ahead
#else
                        if (++n == 32 || i == 16 * mine - 1) { attend(c, skip, first, first + len, q[0], n, w, s, o[0], S.scratch[t], S.stride); for (int z = 0; z < n; z++) memcpy(to[z], o[z], HD * 4); n = 0; }
#endif
                    }
                }
                if (!a.local && !S.compact) for (int g = 0; g < S.n_groups; g++) {       // BF16 global layers of long contexts: all queries of this thread that have the same prefix, together
                    const Shared &L = S.shr[t]; Tail tails[MAX_POS]; int nq = 0, nt = 0;
                    for (int u = 0; u < S.n_runs; u++) if (S.run_group[u] == g) {
                        const int r = S.run_req[u], m0 = S.run_first[u], len = S.run_len[u], first = S.n_ctx[r], j0 = (m0 ^ side) & 1, mine = (len - j0 + 1) / 2; if (mine <= 0) continue;
                        tails[nt] = {S.kv(l, head, r), first, first + len};
                        for (int i = 0; i < 16 * mine; i++, nq++) {
                            const int h = i / mine, j = j0 + 2 * (i % mine), m = m0 + j; float *const x = L.q + (size_t)nq * HD; memcpy(x, e.Y + (size_t)m * LY + (16 * head + h) * HD, HD * 4); Engine::head_norm(x, 3.87f, 0);
                            L.of[nq] = nt; L.to[nq] = place(m, h);
                            L.see[nq][0] = j >= 63 ? ~0ull : (2ull << j) - 1; L.see[nq][1] = j < 64 ? 0 : (2ull << (j - 64)) - 1;
                        }
                        nt++;
                    }
                    if (nq) attend_shared(S.kv(l, head, S.group_src[g]), S.group_pre[g], tails, L.q, nq, L.of, L.see, L.to, L);
                }
            }
            e.bar(t);
            {
                alignas(64) float x[256]; const int h0 = QH / T * t; const float *const out = e.Z + (size_t)t * MAX_POS * 1024;                    // [m][8 heads][HD]
                for (int m = 0; m < M; m++) for (int b = 0; b < 4; b++) {
                    const float *r = out + (size_t)(m * 8 + 2 * b) * HD, *g = e.Y + (size_t)m * LY + 4096 + (h0 + 2 * b) * HD;
                    for (int i = 0; i < 256; i += 16) _mm512_store_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(r + i), sigmoid512(_mm512_loadu_ps(g + i))));
                    quantize(x, e.O, m, 4 * t + b);
                }
            }
            e.tick(t, a.local ? 14 : 4); e.bar(t, a.out); e.tick(t, 3);     // the clock of thread 0: attention of the 13 global layers apart from that of the 39 local ones
            products(S, t, e.O, M, e.Y); e.tick(t, 5); e.bar(t); e.tick(t, 3);
            e.squares_part(t, 1, e.Y, M); e.bar(t); e.add_normed(t, e.Y, M, a.n2, 1e-8f, 1, 0); e.bar(t); e.norm_quant(t, e.X, M, a.n3, 1, 1e-5f, e.A, 0); e.bar(t, a.up); e.tick(t, 1);
            swiglu(S, t, e.A, M, e.W); e.tick(t, 6); e.bar(t, a.down); e.tick(t, 3);
            products(S, t, e.W, M, e.Y); e.tick(t, 7); e.bar(t); e.tick(t, 3);
            if (a.d2.w.q) for (int m = 0; m < M; m++) for (int i = e.g0(t, DG) * 256; i < e.g0(t + 1, DG) * 256; i += 16) { float *y = e.Y + (size_t)m * D + i; _mm512_storeu_ps(y, _mm512_add_ps(_mm512_loadu_ps(y), _mm512_loadu_ps(y + (size_t)MAX_POS * D))); }
            e.squares_part(t, 1, e.Y, M); e.bar(t); e.add_normed(t, e.Y, M, a.n4, 1e-8f, 1, 0); e.bar(t); e.tick(t, 1);
        }
        if (e.n_need) {
            const float *src = e.X;
            if (e.n_need < M) { for (int i = 0; i < e.n_need; i++) if (i % T == t) memcpy(e.Y + (size_t)i * D, e.X + (size_t)e.need_row[i] * D, D * 4); e.bar(t); e.squares_part(t, 0, e.Y, e.n_need); e.bar(t); src = e.Y; }
            e.norm_quant(t, src, e.n_need, e.norm, 0, 1e-5f, e.A, 0); e.bar(t, e.head_step);
            vocabulary(S, t, e.A, e.n_need, TOP); e.tick(t, 8);
        }
        e.bar(t); e.tick(t, 3);
    }
    // Rows: runs of (request, tokens after its committed ones). need[m]: the 64 best logits of row m go to id and logit, in row order.
    // commit = false: the positions of the pass do not count yet, and the caller says for every run how many of its first rows do (commit()): rows
    // that were computed for a guessed token which was not the one that came are computed again later, over the same slots.
    void commit(int r, int n) { n_ctx[r] += n; settle(r); if (compact && via[r] < 0) age(r); }
    void forward(const std::vector<std::pair<int, std::vector<int>>> &runs, const std::vector<uint8_t> &need, int *tok, int *id, float *logit, bool commit_all = true) {
        int M = 0; n_runs = 0; e.n_need = 0;
        for (const auto &run : runs) {
            const int r = run.first, len = (int)run.second.size(); if (!len) continue;
            if (M + len > MAX_POS || n_ctx[r] + len > cap_r) die("bad pass");
            run_req[n_runs] = r; run_first[n_runs] = M; run_len[n_runs++] = len;
            for (int j = 0; j < len; j++, M++) { tok[M] = run.second[j]; row_req[M] = r; e.pos[M] = n_ctx[r] + j; own(r, e.pos[M] / 32); if (need[M]) e.need_row[e.n_need++] = M; }
        }
        if (engine_pass) {                                              // the same rows through gx_forward and gx_commit
            if (R != 1 || n_runs != 1 || e.n_ctx != n_ctx[0]) die("the engine's own pass takes one request");
            gx_forward(&e, M, tok, 0, need.data(), id, logit); gx_commit(&e, M, 0); n_ctx[0] += M; return;
        }
        n_groups = 0;
        for (int u = 0; u < n_runs; u++) {
            const int r = run_req[u], first = n_ctx[r], src = via[r] >= 0 ? via[r] : r; run_group[u] = -1;
            const int pre = compact ? (via[r] >= 0 ? n_ctx[src] : border[r]) / far_::SLOTS : via[r] >= 0 ? via_len[r] : first & ~31;      // compact: the first unit that is not the same for all who use the units of src
            if (compact && first + run_len[u] - pre * far_::SLOTS > ring) die("a request has more slots after its 8-bit units than its ring holds");
            if (!compact && (!stream_from || pre < stream_from || ((first + run_len[u] + 31) & ~31) - pre > LTAIL)) continue;      // compact: every run has a group
            int g = 0; while (g < n_groups && (group_src[g] != src || group_pre[g] != pre)) g++;
            if (g == n_groups) group_src[g] = src, group_pre[g] = pre, n_groups++;
            run_group[u] = g;
        }
        if (compact) { int k = 0; for (int g = 0; g < n_groups; g++) { group_at[g] = k; for (int u = 0; u < n_runs; u++) if (run_group[u] == g) for (int j = 0; j < run_len[u]; j++) grow[k++] = run_first[u] + j; } group_at[n_groups] = k; }
        e.M = M; e.tok = tok; e.next = 0;
        e.pool.run([](void *c, int t) { pass(*(Many *)c, t); }, this);
        for (int i = 0; i < e.n_need; i++) e.merge(i, TOP, id + i * TOP, logit + i * TOP);
        if (commit_all) for (int u = 0; u < n_runs; u++) commit(run_req[u], run_len[u]);
    }
    // Positions [from, to) of request `src` become those of request `dst`: keys and values of a position depend on the tokens up to it only.
    // Where the range reaches the end of a chunk, that chunk of `src` is complete and is mapped a second time, also in place of a copy that
    // `dst` had begun: so two requests hold every whole chunk of their common tokens once, however the passes cut it. Other slots are copied.
    // Compact: the units of a whole document stay where they are, and so do the whole units of its ring; the ring slots of the unit in which it
    // ends are copied, and so are slots that one request takes from the ring of another.
    void share(int src, int dst, int from, int to) {
        const int keep = keep_of(to); if (!can_give(src, from, to)) die("a prefix to share has lost the keys and values of its local layers");
        if (compact) {
            if (is_doc[src]) {                                              // all of a document (can_give): its units, grids and whole ring units are used where they are
                if (n_ctx[dst] || nend[dst] || via[dst] >= 0) die("a request takes a document before anything else");
                via[dst] = src; via_len[dst] = to; border[dst] = border[src]; nfirst[dst] = nend[dst] = to / far_::SLOTS; if (to % far_::SLOTS) ngrow(dst, to / far_::SLOTS + 1);
                for (int g = 0; g < GH; g++) { far_::Cache &d = far(dst, g); const far_::Cache &c = far(src, g); d.units = c.units; d.grid = c.grid; for (int q = to & ~(far_::SLOTS - 1); q < to; q++) near_copy(c, d, q); }
            } else {                                                        // slots of the ring of a request that took the same document
                if (via[dst] < 0 || via[dst] != via[src] || from != n_ctx[dst]) die("requests share slots after the same document only");
                ngrow(dst, (to + far_::SLOTS - 1) / far_::SLOTS);
                for (int g = 0; g < GH; g++) for (int q = from; q < to; q++) near_copy(far(src, g), far(dst, g), q);
            }
        }
        for (int p = from; p < to;) {
            const int j = p / 32, end = std::min(to, 32 * j + 32);
            if (compact && end == 32 * j + 32 && j < keep) {            // a whole chunk that `dst` will never see from a local layer: it needs nothing of it
                if (chunk[dst][j] >= 0) let_go(dst, j), nothing(at(dst, j), CB);
                p = end; continue;
            }
            if (end == 32 * j + 32) {
                const int f = chunk[src][j], old = chunk[dst][j]; if (f < 0) die("a chunk to share is not there");
                if (old != f) {
                    if (old >= 0) let_go(dst, j);
                    put(dst, j, f, PROT_READ); if (j >= keep) needs[dst][j] = 1, live[f]++;
#ifdef MADV_POPULATE_READ
                    if (whole[f]) madvise(at(dst, j), FULLB, MADV_POPULATE_READ);          // of a thin chunk only the pages that exist may be touched: they come as they are read
#endif
                }
                p = end; continue;
            }
            own(dst, j);
            for (int l = 0; l < e.layers; l++) if (place[l] >= 0) for (int h = 0; h < 2; h++) {
                const KV f = kv(l, h, src), g = kv(l, h, dst);
                for (int slot = p; slot < end; slot++) {
                    const uint16_t *x = k_at(f, slot) + 2 * (slot % 16); uint16_t *y = k_at(g, slot) + 2 * (slot % 16);
                    for (int i = 0; i < 64; i++, x += 32, y += 32) memcpy(y, x, 4);
                    x = v_at(f, slot) + slot % 2; y = v_at(g, slot) + slot % 2;
                    for (int i = 0; i < HD; i++) y[2 * i] = x[2 * i];
                }
            }
            p = end;
        }
        n_ctx[dst] = to; settle(dst);
        if (!compact && is_doc[src] && !from) via[dst] = src, via_len[dst] = to & ~31;   // every whole chunk below `to` is the document's own
    }
    // A request ends: chunks that no other request maps go back to the system, and so do its compact slots.
    void release(int r) {
        if (engine_pass) { gx_rewind(&e, 0); n_ctx[r] = 0; return; }
        for (int j = 0; j < CR; j++) if (chunk[r][j] >= 0) let_go(r, j);
        nothing(at(r, 0), (size_t)CR * CB);
        if (compact) {
            if (fallocate(cfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)(crun(r, 0) - (uint8_t *)cbase), (off_t)GH * CRUN)) die("cannot free compact keys and values");
            used -= (size_t)std::max(0, nend[r] - nfirst[r]) * UNEAR + (size_t)ufar[r] * UFAR; border[r] = ufar[r] = nfirst[r] = nend[r] = 0; fresh_caches(r);
        }
        n_ctx[r] = 0; low[r] = 0; via[r] = -1; via_len[r] = 0;
    }
    size_t in_file() const { struct stat st; size_t n = 0; if (fd >= 0) fstat(fd, &st), n += (size_t)st.st_blocks * 512; if (cfd >= 0) fstat(cfd, &st), n += (size_t)st.st_blocks * 512; return n; }      // what the system holds for the files

    // The keys and values of request r as a file: the global layers of every chunk (BF16), the local layers of the chunks that the next position
    // can see, and with compact global layers, after the chunks, for every head its grids, its units and the units of its ring from the border on.
    // Written and read past the page cache, which would count as memory of this process.
    static void write_all(int f, const char *p, size_t n, off_t o) { for (size_t i = 0; i < n;) { const ssize_t r = pwrite(f, p + i, n - i, o + i); if (r <= 0) die("cannot write the keys and values of a document"); i += r; } }
    static bool read_all(int f, char *p, size_t n, off_t o) { for (size_t i = 0; i < n;) { const ssize_t r = pread(f, p + i, n - i, o + i); if (r <= 0) return false; i += r; } return true; }
    enum { IO = 4 << 20 };
    void save(int r, const std::vector<int> &toks, const std::string &path) const {
        const int n = n_ctx[r], C = (n + 31) / 32, first = keep_of(n); const size_t front = 4096 + Engine::pages((size_t)n * 4), units = (size_t)border[r] / far_::SLOTS * far_::UNIT;
        char *const buf = (char *)aligned_alloc(4096, std::max((size_t)IO, std::max(FULLB, front))); const std::string part = path + ".part";
        const int out = open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644); if (out < 0) die("cannot write", part.c_str());
        memset(buf, 0, front); DocHead h = {{'G', 'L', 'M', 'R', 'K', 'V', '0', '3'}, n, first, e.layers, e.window, compact, border[r], ring, CB, FULLB, LOCALB}; memcpy(buf, &h, sizeof h); memcpy(buf + 4096, toks.data(), (size_t)n * 4);
        write_all(out, buf, front, 0); off_t o = front;
        for (int j = 0; j < C; j++) {
            const char *c = at(r, j); const size_t size = j >= first ? FULLB : THINB; if (!size) continue;
            memcpy(buf, j >= first ? c : c + LOCALB, size); write_all(out, buf, size, o); o += size;
        }
        const auto piece = [&](const void *x, size_t size) { for (size_t i = 0; i < size; i += IO) { const size_t k = std::min((size_t)IO, size - i), all = Engine::pages(k); memset(buf, 0, all); memcpy(buf, (const char *)x + i, k); write_all(out, buf, all, o); o += all; } };
        for (int g = 0; g < (compact ? GH : 0); g++) {
            const far_::Cache &c = far(r, g); piece(&c.grid, sizeof c.grid); piece(c.units, units);
            for (int u = border[r] / far_::SLOTS; u < (n + far_::SLOTS - 1) / far_::SLOTS; u++) piece(ring_keys(r, g, u), far_::UNIT), piece(ring_values(r, g, u), far_::UNIT);
        }
        if (close(out) || rename(part.c_str(), path.c_str())) die("cannot write", path.c_str());
        free(buf);
    }
    bool load(int r, const std::vector<int> &toks, const std::string &path) {
        const int in = open(path.c_str(), O_RDONLY | O_DIRECT); if (in < 0) return false;
        const int n = (int)toks.size(), C = (n + 31) / 32, first = keep_of(n), b = compact ? n / far_::FAR * far_::FAR : 0; const size_t front = 4096 + Engine::pages((size_t)n * 4), units = (size_t)b / far_::SLOTS * far_::UNIT;
        char *const buf = (char *)aligned_alloc(4096, std::max((size_t)IO, std::max(FULLB, front))); DocHead h; bool ok = read_all(in, buf, front, 0);
        if (ok) { memcpy(&h, buf, sizeof h); ok = !memcmp(h.magic, "GLMRKV03", 8) && h.n == n && h.first_whole == first && h.layers == e.layers && h.window == e.window && h.compact == compact && h.border == b && h.chunk == CB && h.whole == FULLB && h.local == LOCALB && !memcmp(buf + 4096, toks.data(), (size_t)n * 4); }
        off_t o = front;
        for (int j = 0; ok && j < C; j++) {
            const bool all = j >= first; const size_t size = all ? FULLB : THINB; if (!size) continue;
            if (!read_all(in, buf, size, o)) die("the file of a document is cut short:", path.c_str());
            o += size; put(r, j, fresh(all), PROT_READ | PROT_WRITE); char *const c = at(r, j);
            if (all) memcpy(c, buf, FULLB), needs[r][j] = 1, live[chunk[r][j]]++; else memcpy(c + LOCALB, buf, THINB);
        }
        const auto piece = [&](void *x, size_t size) { for (size_t i = 0; i < size; i += IO) { const size_t k = std::min((size_t)IO, size - i), all = Engine::pages(k); if (!read_all(in, buf, all, o)) die("the file of a document is cut short:", path.c_str()); memcpy((char *)x + i, buf, k); o += all; } };
        if (ok && compact) {
            border[r] = b; ufar[r] = nfirst[r] = nend[r] = b / far_::SLOTS; take((size_t)ufar[r] * UFAR); ngrow(r, (n + far_::SLOTS - 1) / far_::SLOTS);
            for (int g = 0; g < GH; g++) {
                far_::Cache &c = far(r, g); piece(&c.grid, sizeof c.grid); piece(c.units, units);
                for (int u = b / far_::SLOTS; u < (n + far_::SLOTS - 1) / far_::SLOTS; u++) piece(ring_keys(r, g, u), far_::UNIT), piece(ring_values(r, g, u), far_::UNIT);
            }
        }
        close(in); free(buf); if (ok) n_ctx[r] = n, low[r] = first;
        return ok;
    }

    // A context that the engine saved (gx_save with 8-bit units, or engine/ long/renew_context from a context of its first 8-bit format)
    // becomes request r. Global layers: the units, the grids, and the slots of the saved ring from the border on. Local layers: the chunks of
    // the saved ring that the next position can see. With --engine-pass the engine loads it itself (gx_load).
    static Imported saved(const std::string &dir) {
        Imported im; im.dir = dir; int32_t s[13]; FILE *f = fopen((dir + "/state.bin").c_str(), "rb"); if (!f || fread(s, 4, 13, f) != 13) die("cannot read", (dir + "/state.bin").c_str()); fclose(f);
        struct stat st; if (s[0] != 0x676c6d32 || s[9] != (far_::SLOTS << 20 | far_::UNIT) || stat((dir + "/local.bin").c_str(), &st) || s[5] < 32 || st.st_size % (s[5] / 32) || s[10] % far_::FAR || s[10] > s[1] || s[1] - s[10] >= far_::FAR) die("not a context saved with 8-bit units:", dir.c_str());
        im.n = s[1]; im.ring = s[5]; im.cap = s[8]; im.border = s[10]; im.fresh = s[12]; im.stride = st.st_size / (s[5] / 32); return im;
    }
    void import(int r, const Imported &im) {
        if (!compact || im.n > cap_r || im.stride < LOCALB || !thin) die("a saved context needs --compact and thin chunks:", im.dir.c_str());
        const int C = (im.n + 31) / 32, ringc = im.ring / 32, first = keep_of(im.n); if (C - first > ringc) die("the saved ring is shorter than the window:", im.dir.c_str());
        const size_t units = (size_t)im.border / far_::SLOTS * far_::UNIT, saved_ring = (size_t)im.fresh * HD * 4; char *const buf = (char *)aligned_alloc(4096, std::max((size_t)IO, std::max(Engine::pages(LOCALB), Engine::pages(saved_ring) + 4096)));
        border[r] = im.border; ufar[r] = nfirst[r] = nend[r] = im.border / far_::SLOTS; take((size_t)ufar[r] * UFAR); ngrow(r, (im.n + far_::SLOTS - 1) / far_::SLOTS);
        int in = open((im.dir + "/global.bin").c_str(), O_RDONLY | O_DIRECT); if (in < 0) die("cannot open", (im.dir + "/global.bin").c_str());
        for (int g = 0; g < GH; g++) for (size_t i = 0; i < units; i += IO) { const size_t k = std::min((size_t)IO, units - i); if (!read_all(in, buf, k, (off_t)((size_t)g * (im.cap / far_::SLOTS) * far_::UNIT + i))) die("the saved units are cut short:", im.dir.c_str()); memcpy(far(r, g).units + i, buf, k); }
        close(in);
        in = open((im.dir + "/recent.bin").c_str(), O_RDONLY); if (in < 0) die("cannot open", (im.dir + "/recent.bin").c_str());
        const off_t rings = 4096 * (off_t)(GH * sizeof(far_::Grid) / 4096 + 1);
        for (int g = 0; g < GH; g++) {
            far_::Cache &c = far(r, g), old; if (!read_all(in, (char *)&c.grid, sizeof c.grid, (off_t)g * sizeof c.grid) || !read_all(in, buf, saved_ring, rings + (off_t)g * saved_ring)) die("the saved ring is cut short:", im.dir.c_str());
            old.keys = (uint16_t *)buf; old.values = old.keys + (size_t)im.fresh * HD; old.ring = im.fresh;
            for (int q = im.border; q < im.n; q++) near_copy(old, c, q);
        }
        posix_fadvise(in, 0, 0, POSIX_FADV_DONTNEED); close(in);
        in = open((im.dir + "/local.bin").c_str(), O_RDONLY | O_DIRECT); if (in < 0) die("cannot open", (im.dir + "/local.bin").c_str());
        for (int j = first; j < C; j++) {
            if (!read_all(in, buf, Engine::pages(LOCALB), (off_t)(j % ringc) * im.stride)) die("the saved local layers are cut short:", im.dir.c_str());
            put(r, j, fresh(true), PROT_READ | PROT_WRITE); memcpy(at(r, j), buf, LOCALB); needs[r][j] = 1; live[chunk[r][j]]++;
        }
        close(in); free(buf); n_ctx[r] = im.n; low[r] = first;
    }
};

// ---- jobs ------------------------------------------------------------------------------------------------------------------------
struct Job { std::string tag; bool greedy; std::vector<int> prompt; int n_new, n_prompt = 0, d = 0, doc = -1; uint64_t seed = 1; };      // d: tokens that its prompt takes from document `doc`; with compact layers `prompt` keeps only what comes after them
struct Slot { bool live = false, mixed = false; int job = -1; std::vector<int> toks; int n_in = 0, n_gen = 0, copied = 0; ref_sampler smp; std::vector<Fp> fps; double t0 = 0, t_first = 0; };     // mixed: it took positions from a request that is not a document
static bool is_stop(int t) { return t == 200001 || t == 200008; }       // end of text, end of turn
static std::vector<int> ids_of(const std::string &path) { FILE *p = fopen(path.c_str(), "rb"); if (!p) die("cannot open", path.c_str()); std::vector<int> v; int32_t t; while (fread(&t, 4, 1, p) == 1) v.push_back(t); fclose(p); return v; }
static int agree(const int *a, const int *b, int n) {                   // how many of the first n ids are the same
    int i = 0;
    for (; i + 16 <= n; i += 16) { const __mmask16 m = _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)); if (m) return i + __builtin_ctz(m); }
    while (i < n && a[i] == b[i]) i++;
    return i;
}
static int layers_of(const std::string &dir) { std::ifstream f(dir + "/index.txt"); if (!f) die("cannot open index.txt"); std::string w; int layers = 0; while (f >> w) { if (w == "layers") f >> layers; else if (w == "D.norm") die("serve_many takes the weights of the target only (index.txt without the D.* lines)"); } return layers; }

int main(int argc, char **argv) {
    std::string dir, list, prompts, out, cache, import; std::vector<std::string> doc_files; double room_gb = 0, kv_gb = 0, overbook = 1, disk_share = 0.4, disk_gbs = 0, turn = 0, chain_p = 0.6, chain_low = 0.15; int resident = 0, chain = 0; bool drain = false;
    int R = 32, rows = 64, cap_r = 0, n_new = 240, streamed = -1, first = 1, last = 1 << 30, which_sweep = 1, doc_rows = 64, stream_from = 4096, compact = 0; uint64_t seed = 1; bool share = true, engine_pass = false, thin = true, windowed = true;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i]; const auto next = [&] { if (i + 1 >= argc) die("missing value after", a.c_str()); return argv[++i]; };
        if (a == "--weights") dir = next(); else if (a == "--jobs") list = next(); else if (a == "--prompts") prompts = next(); else if (a == "--out") out = next();
        else if (a == "--room-gb") room_gb = atof(next()); else if (a == "--kv-gb") kv_gb = atof(next()); else if (a == "--overbook") overbook = atof(next()); else if (a == "--disk-share") disk_share = atof(next()); else if (a == "--disk-gbs") disk_gbs = atof(next()); else if (a == "--slots") R = atoi(next()); else if (a == "--rows") rows = atoi(next());
        else if (a == "--slot-cap") cap_r = atoi(next()); else if (a == "-n") n_new = atoi(next()); else if (a == "--seed") seed = strtoull(next(), 0, 10);
        else if (a == "--streamed") streamed = atoi(next()); else if (a == "--no-share") share = false; else if (a == "--engine-pass") engine_pass = true;
        else if (a == "--first") first = atoi(next()); else if (a == "--last") last = atoi(next());
        else if (a == "--engine-sweep") which_sweep = 0; else if (a == "--alternate") which_sweep = 2; else if (a == "--lean-rows") lean::most = atoi(next());
        else if (a == "--doc") doc_files.push_back(next()); else if (a == "--doc-rows") doc_rows = atoi(next()); else if (a == "--doc-cache") cache = next();
        else if (a == "--no-thin") thin = false; else if (a == "--no-window") windowed = thin = false; else if (a == "--stream-from") stream_from = atoi(next());
        else if (a == "--compact") compact = 1; else if (a == "--doc-import") import = next();
        else if (a == "--resident") resident = atoi(next()); else if (a == "--turn") turn = atof(next());
        else if (a == "--order") { const std::string o = next(); if (o == "drain") drain = true; else if (o != "list") die("--order is list or drain, not", o.c_str()); }
        else if (a == "--chain") chain = atoi(next()); else if (a == "--chain-p") chain_p = atof(next()); else if (a == "--chain-low") chain_low = atof(next());
        else die("unknown option", a.c_str());
    }
    if (dir.empty() || list.empty() || prompts.empty() || out.empty() || room_gb <= 0) die("usage: serve_many --weights DIR --jobs LIST --prompts PREFIX --out PREFIX --room-gb X [--slots 32] [--rows 64] [--kv-gb X] [--compact] [--doc FILE]... [--doc-rows 64] [--doc-cache PREFIX] [--doc-import DIR] [--slot-cap N] [-n 240] [--seed 1] [--streamed -1] [--no-share] [--no-thin] [--no-window] [--first A --last B] [--engine-pass]");
    if (engine_pass) thin = windowed = false;                           // the engine's own pass has its own memory

    std::vector<std::vector<int>> docs; for (const auto &f : doc_files) { docs.push_back(ids_of(f)); if (docs.back().empty()) die("no tokens in", f.c_str()); }
    std::vector<Job> jobs;
    {
        std::ifstream f(list); if (!f) die("cannot open", list.c_str());
        std::string line; int n = 0;
        while (std::getline(f, line)) {
            std::istringstream s(line); Job j; std::string mode; if (!(s >> j.tag >> mode)) continue;
            if (!(s >> j.n_new)) j.n_new = n_new;
            if (!(s >> j.seed)) j.seed = seed;                         // a job's own seed: the same prompt sampled again gives another reply
            if (++n < first || n > last) continue;
            if (mode != "greedy" && mode != "sample") die("bad mode in", list.c_str());
            j.greedy = mode == "greedy"; j.prompt = ids_of(prompts + "." + j.tag + ".prompt");
            if (j.prompt.size() < 2) die("a prompt has at least two tokens:", j.tag.c_str());
            j.n_prompt = (int)j.prompt.size();
            jobs.push_back(j);
        }
    }
    if (jobs.empty()) die("no jobs");
    int longest = 0; for (const Job &j : jobs) longest = std::max(longest, j.n_prompt + j.n_new);
    for (const auto &d : docs) longest = std::max(longest, (int)d.size());
    if (!cap_r) cap_r = std::max(576, (longest + 31) & ~31);
    if (R < 1 || rows < R || rows > MAX_POS || doc_rows < 1 || doc_rows > MAX_POS || cap_r % 32 || cap_r < longest) die("need 1 <= slots <= rows <= 96, 1 <= doc-rows <= 96 and a slot capacity that is a multiple of 32 and holds the longest job and document");
    R = std::min(R, (int)jobs.size());
    // --engine-pass with a saved context: the engine loads it for every job, and the document only says which tokens it has.
    Imported im; if (!import.empty()) { im = Many::saved(import); if (docs.empty() || (int)docs[0].size() != im.n || !compact) die("--doc-import takes --compact and the tokens of the saved context as the first --doc"); }
    const int H = engine_pass ? 0 : (int)docs.size(), RT = H + R;       // requests 0 .. H - 1 hold the documents
    const int keep = resident > 0 && resident < H ? resident : H; const bool paging = keep < H;      // documents in memory at a time
    if (paging && (!compact || !share || kv_gb > 0)) die("--resident takes --compact, and neither --no-share nor --kv-gb");
    if (chain < 0 || chain >= MAX_POS || (chain && (!compact || engine_pass))) die("--chain takes --compact, and fewer rows than a pass has");
    if (engine_pass && (R != 1 || docs.size() != (import.empty() ? 0u : 1u))) die("--engine-pass takes one request, and no document but a saved context");
    if (engine_pass && !import.empty()) for (const Job &j : jobs) if ((int)j.prompt.size() <= im.n || agree(j.prompt.data(), docs[0].data(), im.n) != im.n) die("with --engine-pass and a saved context every prompt starts with its tokens:", j.tag.c_str());

    // Memory. The keys and values are bounded by the budget; the engine reserves a small context of its own that is never touched and plans the
    // weights from the rest. While no context reaches the window (long = false) every chunk stays whole and the count is that of the chunks.
    // Beyond that a request holds, of its own, the global layers of every chunk and the local layers of the chunks in its window.
    // Compact: a document holds 8-bit units up to its last multiple of 512 slots and BF16 ring slots after that (a whole ring while it is read);
    // a request holds ring slots only, from the unit of 64 in which its document ends.
    const Many::Sizes sz = Many::sizes(layers_of(dir), compact); const size_t global = compact ? sz.unear : sz.thin;       // bytes of the global layers: for 32 slots, compact for 64 ring slots
    const int window = 2048, WIN = (window + 31 + MAX_POS + 31) / 32 + 1; const bool lng = thin && longest >= window;
    if (compact && !lng && !engine_pass) die("--compact is for contexts beyond the window of the local layers (2,048 positions) and needs thin chunks");
    const auto chunks_of = [&](const Job &j) { return (j.n_prompt + j.n_new + 31) / 32; };
    const auto units_of = [&](const Job &j) { return (j.n_prompt + j.n_new + 63) / 64; };
    const auto cost = [&](int own_g, int in_window) { return (size_t)std::max(0, own_g) * global + (size_t)std::max(0, in_window) * sz.local; };      // of the chunks (compact: ring units) whose global layers a request will yet write, and of the chunks that will be whole at one time for its sake
    const auto doc_of = [&](const std::vector<int> &p) { int best = 0; if (share) for (const auto &d : docs) if (p.size() > d.size() && agree(p.data(), d.data(), (int)d.size()) == (int)d.size()) best = std::max(best, (int)d.size()); return best; };     // tokens that a prompt takes from a document: it starts with all of it
    int ring = Many::ring_least();
    // A document that is given twice is held twice (the cost of two different documents of that length): the jobs on it go to the copies in turn.
    { std::vector<int> turn(docs.size(), 0);
      for (Job &j : jobs) { j.d = doc_of(j.prompt); std::vector<int> same; for (size_t i = 0; i < docs.size(); i++) if (j.d && (int)docs[i].size() == j.d && agree(j.prompt.data(), docs[i].data(), j.d) == j.d) same.push_back((int)i); if (!same.empty()) j.doc = same[turn[same[0]]++ % same.size()]; } }
    if (compact && !engine_pass) for (Job &j : jobs) {
        if (!j.d) die("with --compact every job starts with a document:", j.tag.c_str());
        ring = std::max(ring, (63 + j.n_prompt + j.n_new - j.d + 63) & ~63);
        std::vector<int>(j.prompt.begin() + j.d, j.prompt.end()).swap(j.prompt);      // 84 prompts on a document of 127K tokens are 43 MB that nobody needs
    }
    size_t budget = 0, doc_reserve = 0;                                 // doc_reserve: what the documents in memory may take of the budget
    if (engine_pass) budget = 0;
    else if (kv_gb > 0) budget = (size_t)(kv_gb * 1e9);
    else if (!lng) budget = (size_t)RT * (cap_r / 32) * sz.full;
    else {
        std::vector<size_t> each_doc;
        for (const auto &d : docs) {
            const int n = (int)d.size(), c = (n + 31) / 32, b = n / far_::FAR * far_::FAR;
            each_doc.push_back(compact ? (size_t)(b / 64) * sz.ufar + (size_t)far_::BLOCK * sz.unear + (size_t)std::min(c, WIN) * sz.local : cost(c, std::min(c, WIN)));      // at most 512 slots are in its ring
        }
        std::sort(each_doc.begin(), each_doc.end(), std::greater<size_t>()); for (int i = 0; i < keep; i++) budget += each_doc[i];      // --resident: any `keep` of them fit at one time
        doc_reserve = budget;
        std::vector<size_t> each; for (const Job &j : jobs) { const int d = j.d, c = chunks_of(j); each.push_back(cost(compact ? units_of(j) - d / 64 : c - d / 32, std::min(c - d / 32, WIN))); }
        std::sort(each.begin(), each.end(), std::greater<size_t>()); size_t all = 0; for (int i = 0; i < R; i++) all += each[i];      // any R jobs fit at one time
        budget += compact && overbook < 1 ? std::max(each[0], (size_t)(overbook * all)) : all;      // --overbook: a share of that; the rule below keeps it safe
    }
    if (!lng && !engine_pass) for (const Job &j : jobs) if ((size_t)chunks_of(j) * sz.full > budget) die("--kv-gb is too small for", j.tag.c_str());
    // Beside the keys and values: the work arrays of the attention, the page tables of what the requests map (8 bytes for 4 KB), and with compact
    // global layers the caches of every request and head with their grids.
    const int cap_e = engine_pass ? cap_r : 64, scratch_r = compact && windowed ? std::min(cap_r, window + 32 + MAX_POS + 32) : cap_r;
    size_t lists = (size_t)R * longest * 4; for (const auto &d : docs) lists += d.size() * 8; for (const Job &j : jobs) lists += j.prompt.size() * 4;      // the tokens of the requests, of the documents (twice) and of the waiting jobs
    if (chain) for (size_t h = 0; h < docs.size(); h++) if (std::find(doc_files.begin(), doc_files.begin() + h, doc_files[h]) == doc_files.begin() + h) lists += docs[h].size() * 16;      // --chain: where every three tokens of a document stand
    size_t tables = 0;                                                  // page tables: of all that a request can map, or compact of what the budget allows
    if (!engine_pass) tables = compact ? budget / 400 + ((size_t)RT << 16) : (size_t)RT * (cap_r / 32) * (lng ? global : sz.full) / 400;
    const size_t room = (size_t)(room_gb * 1e9), work = engine_pass ? (compact ? 0 : (size_t)T * 32 * (cap_e + 32) * 6) : (size_t)T * (32 * Many::row_stride(scratch_r) * 6 + (compact ? 0 : Shared::bytes())) + tables + (size_t)RT * sz.gh * (compact ? 2048 : 0) + lists;
    if (budget + work >= room) die("--room-gb is too small for the keys and values");
    // The engine's plan reads a few attention outputs from the disk in every pass to have room for faster codes, or, when the weights do not fit at
    // all, all 52 of them, then queries and gates. With many requests on long documents the room is short by something in between, or by more: then
    // the driver says which matrices are read in every pass, as few bytes as it takes. First the 52 attention outputs, then the 52 query projections,
    // then the 52 gates (14 MB each; a layer whose query and gate both come from the disk has one more step), then down projections (65 MB each, and
    // the reader's four slots grow to that size). It writes an index of its own for the run, OUT.weights/index.txt beside links to the files, in which
    // exactly these are marked `disk`, and asks the engine for all of them. The engine counts every such matrix at the size of the largest, so the room
    // it is given is smaller by that error. Its work arrays and vectors are taken as 96 MB; it says so itself if that was too little.
    std::string wdir = dir; size_t engine_room = room - budget - work;
    if (streamed < 0 && !engine_pass) {
        struct Rec { std::string file, kind, name, rest; size_t bytes = 0, at = 0, wider = 0; char what = 0; bool disk = false; }; std::vector<Rec> recs; std::vector<std::string> files;      // wider: bytes that a TABLED matrix gains when the engine unpacks it for speed
        std::ifstream f(dir + "/index.txt"); std::string line, file; size_t need = 0;
        while (std::getline(f, line)) {
            std::istringstream in(line); Rec x; if (!(in >> x.kind)) continue;
            if (x.kind == "file") { in >> file; if (std::find(files.begin(), files.end(), file) == files.end()) files.push_back(file); continue; }
            x.file = file; in >> x.name; std::getline(in, x.rest);
            if (x.kind == "mat" || x.kind == "disk") {
                size_t v[8]; std::istringstream r(x.rest); for (size_t &y : v) r >> y;      // code, outputs, inputs, place, bytes, gap, side, records
                x.bytes = Engine::pages(v[4]); x.at = v[3]; need += x.bytes; const size_t dot = x.name.rfind('.');
                if (v[0] == TABLED) { Stored m; m.n_out = (int)v[1]; m.n_in = (int)v[2]; m.records = v[7]; x.wider = Engine::pages(m.unpacked_bytes()) - x.bytes; }
                if (x.name[0] == 'L' && dot != std::string::npos) { const std::string k = x.name.substr(dot + 1); if (k == "o" || k == "q" || k == "g" || k == "d") x.what = k[0]; }
            }
            recs.push_back(x);
        }
        for (const Rec &x : recs) if (x.name.size() > 3 && x.name.substr(x.name.size() - 3) == ".d2") for (Rec &y : recs) if (y.what == 'd' && y.name + "2" == x.name) y.what = 0;      // a down projection in two parts: its step has two matrices
        const size_t have = engine_room, all = need + ((size_t)96 << 20);
        if (all > have) {
            std::vector<int> of[4]; for (size_t i = 0; i < recs.size(); i++) for (int k = 0; k < 4; k++) if (recs[i].what == "oqgd"[k]) of[k].push_back((int)i);
            const int most = (int)((of[0].size() + of[1].size() + of[2].size() + of[3].size()) / 4 * 4); int n = 0; size_t out_ = 0, slot = 0;
            size_t wider = 0;                                              // of the matrices that stay in memory
            const auto choose = [&](int n) {
                for (Rec &x : recs) x.disk = false;
                out_ = 0; slot = 0; wider = 0; int left = n;
                for (int k = 0; k < 4 && left > 0; k++) { const int c = std::min(left, (int)of[k].size()); for (int i = 0; i < c; i++) { Rec &x = recs[of[k][(size_t)i * of[k].size() / c]]; x.disk = true; out_ += x.bytes; slot = std::max(slot, x.bytes); } left -= c; }
                for (const Rec &x : recs) if (!x.disk) wider += x.wider;
                return need - out_ + 4 * slot + ((size_t)96 << 20);
            };
            for (n = 4; n <= most && choose(n) > have; n += 4) {}
            if (n > most) die("--room-gb is too small: not even with every attention matrix and down projection read from the disk in every pass");
            // A fast disk has time to spare in a pass: then more attention matrices come from it, and the memory goes to the unpacked form of the others,
            // which the sweeps read a fifth faster. As many as the disk delivers in --disk-share seconds (0.4), measured on the file of the first one.
            if (disk_share > 0) {
                const Rec &x = recs[of[0].empty() ? 0 : of[0][0]]; const int fd = open((dir + "/" + x.file).c_str(), O_RDONLY | O_DIRECT); double rate = disk_gbs * 1e9;
                if (rate <= 0 && fd >= 0) { char *b = (char *)aligned_alloc(4096, 8 << 20); const double t0 = now(); size_t got = 0; for (ssize_t r; got < ((size_t)256 << 20) && (r = pread(fd, b, 8 << 20, (off_t)(x.at + got))) > 0;) got += (size_t)r; rate = got / (now() - t0); free(b); }
                if (fd >= 0) close(fd);
                const int small = (int)((of[0].size() + of[1].size() + of[2].size()) / 4 * 4), least = n;
                for (;;) { const size_t held = choose(n); if (n + 4 > small || held + wider <= have) break; choose(n + 4); if (out_ > rate * disk_share) break; n += 4; }      // until the rest fits unpacked, or the disk has no more time
                choose(n); fprintf(stderr, "weights: the disk gives %.2f GB/s; %d matrices must come from it, %d more do for the sake of the faster code\n", rate / 1e9, least, n - least);
            }
            wdir = out + ".weights"; mkdir(wdir.c_str(), 0755);
            { std::ofstream o(wdir + "/index.txt"); std::string cur; for (const Rec &x : recs) { if (x.kind == "mat" || x.kind == "disk") { if (x.file != cur) o << "file " << x.file << "\n", cur = x.file; o << (x.disk ? "disk " : "mat ") << x.name << x.rest << "\n"; } else o << x.kind << " " << x.name << x.rest << "\n"; } }
            for (const char *extra : {"embed.bin", "small.bin", "books.bin", "grids.bin"}) if (std::find(files.begin(), files.end(), extra) == files.end()) files.push_back(extra);
            for (const std::string &name : files) { char real[PATH_MAX]; if (!realpath((dir + "/" + name).c_str(), real)) continue; const std::string to = wdir + "/" + name; unlink(to.c_str()); if (symlink(real, to.c_str())) die("cannot link", to.c_str()); }
            streamed = n; engine_room -= (size_t)n * slot - out_;
            fprintf(stderr, "weights: %d matrices (%.2f GB) are read from the disk in every pass, in slots of %.0f MB; index of this run in %s\n", n, out_ / 1e9, slot / 1048576.0, wdir.c_str());
        }
    }
    const double t_load = now();
    Engine &e = *new Engine(wdir, cap_e, engine_room, streamed, 0, compact);
    if (engine_pass && !compact) gx_exact(&e, 1);                       // global layers of a long context with the arithmetic of the short one, which is what this file's BF16 pass has
    Many S(e, RT, cap_r, budget, thin, windowed, compact, engine_pass, ring); S.stream_from = stream_from; for (int h = 0; h < H; h++) S.is_doc[h] = 1; if (!which_sweep) S.sw = ::sweep;
    if (S.WIN != WIN || e.window != window) die("the engine has another window than this file expects");
    static const char *const fmt[2] = {"BF16", "8-bit units and a BF16 ring"};
    fprintf(stderr, "engine: %d requests of up to %d positions, %d documents, %.3f GB for their keys and values (global layers: %s); weights %.2f GB in memory, %.0f%% of them unpacked, %zu matrices read from disk every pass (disk %.2f GB/s); loaded in %.0f s\n",
            R, cap_r, H, budget / 1e9, fmt[compact], e.weights_bytes / 1e9, 100 * e.unpacked_share, e.stream.items.size(), e.disk_rate / 1e9, now() - t_load);

    std::vector<Slot> slot(RT); int active = 0;
    std::vector<char> begun(jobs.size(), 0); size_t n_begun = 0, low_job = 0;      // jobs that have started; every job before low_job has
    // --resident: which documents are in memory, the file that each one comes back from, and what each takes while it is there.
    std::vector<char> here(H, 0), closing(H, 0); std::vector<std::string> doc_path(H); std::vector<size_t> doc_bytes(H, 0); std::vector<double> since(H, 0), left_at(H, 0);
    int n_here = 0; long comings = 0; double t_comings = 0; size_t doc_now = 0;
    const auto imported = [&](int h) { return !import.empty() && doc_files[h] == doc_files[0]; };
    const auto leave = [&](int h) {                                     // its keys and values go back to the system; they are in its file
        const size_t u0 = S.used; S.release(h); if (u0 - S.used != doc_bytes[h]) die("a document gave back another amount of memory than it took");
        slot[h] = Slot(); here[h] = 0; n_here--; doc_now -= doc_bytes[h]; left_at[h] = now();
    };
    const auto arrive = [&](int h) {                                    // and come from there again, the same bytes
        const double t0 = now(); const size_t u0 = S.used; Slot &s = slot[h]; s = Slot(); s.live = true; s.toks = docs[h]; s.n_in = (int)s.toks.size();
        if (imported(h)) S.import(h, im); else if (!S.load(h, s.toks, doc_path[h])) die("the file of a document is not there or belongs to another run:", doc_path[h].c_str());
        doc_bytes[h] = S.used - u0; doc_now += doc_bytes[h]; here[h] = 1; n_here++; closing[h] = 0; since[h] = now(); comings++; t_comings += now() - t0;
    };
    std::vector<int> tok(MAX_POS), id((size_t)MAX_POS * TOP); std::vector<float> z((size_t)MAX_POS * TOP);
    // The documents: read once, or taken from the file of an earlier run.
    for (int h = 0; h < H; h++) {
        Slot &s = slot[h]; s.live = true; s.toks = docs[h]; s.n_in = (int)s.toks.size(); const double t0 = now(); double t_note = t0; long passes = 0; int n_note = 0;
        uint64_t hash = 0xCBF29CE484222325ull; for (int t : s.toks) hash = (hash ^ (uint32_t)t) * 0x100000001B3ull;
        char name[64]; snprintf(name, sizeof name, ".%016llx%s.c%d.kv", (unsigned long long)hash, thin ? "" : ".all", compact); const std::string path = cache + name; doc_path[h] = path;
        size_t u0 = S.used; const auto in = [&] { doc_bytes[h] = S.used - u0; doc_now += doc_bytes[h]; here[h] = 1; n_here++; since[h] = now(); };
        if (paging && n_here == keep) {                                 // no place: it waits in its file, or, if it has none yet, the first document leaves so that this one can be read
            if (imported(h) || (!cache.empty() && !access(path.c_str(), R_OK))) { s = Slot(); printf("document %s: %d tokens, waits in %s\n", doc_files[h].c_str(), (int)docs[h].size(), imported(h) ? import.c_str() : path.c_str()); continue; }
            int first = 0; while (!here[first]) first++; leave(first); u0 = S.used;
        }
        if (paging && !imported(h) && cache.empty()) die("with --resident a document needs a file to come back from: --doc-cache, or the saved context of --doc-import");
        if (imported(h)) { S.import(h, im); in(); printf("document %s: %d tokens, keys and values taken from the saved context %s in %.1f s\n", doc_files[h].c_str(), s.n_in, import.c_str(), now() - t0); continue; }
        if (!cache.empty() && S.load(h, s.toks, path)) { in(); printf("document %s: %d tokens, keys and values taken from %s in %.1f s\n", doc_files[h].c_str(), s.n_in, path.c_str(), now() - t0); continue; }
        while (S.n_ctx[h] < s.n_in) {
            const int at = S.n_ctx[h], len = std::min(std::min(s.n_in - at, doc_rows), compact ? far_::FAR - at % far_::FAR : doc_rows);      // compact: as the engine reads; 512 slots go to 8 bits as soon as they are full, before the next row
            S.forward({{h, std::vector<int>(s.toks.begin() + at, s.toks.begin() + at + len)}}, std::vector<uint8_t>(len, 0), tok.data(), id.data(), z.data()); passes++;
            if (now() - t_note > 60) { fprintf(stderr, "document %s: %d of %d tokens after %.0f s, %.1f tokens per second in the last minute, grids grew coarser %ld times\n", doc_files[h].c_str(), S.n_ctx[h], s.n_in, now() - t0, (S.n_ctx[h] - n_note) / (now() - t_note), S.coarser); t_note = now(); n_note = S.n_ctx[h]; }
        }
        const double t1 = now(); if (!cache.empty()) S.save(h, s.toks, path);
        in();
        printf("document %s: %d tokens read in %.1f s = %.1f tokens per second, %ld passes of up to %d rows%s%s\n", doc_files[h].c_str(), s.n_in, t1 - t0, s.n_in / (t1 - t0), passes, doc_rows, cache.empty() ? "" : "; keys and values written to ", cache.empty() ? "" : path.c_str());
        if (compact) printf("document %s: a grid of a head grew coarser %ld times, the last time when %d slots were in 8 bits\n", doc_files[h].c_str(), S.coarser, S.coarse_at), S.coarser = 0, S.coarse_at = 0;
    }
    if (H) { printf("documents: %.3f GB of keys and values, at most %.3f GB while they were read\n", S.used / 1e9, S.peak / 1e9); fflush(stdout); for (double &c : e.clock) c = 0; }
    if (paging) printf("documents: %d of %d are in memory at a time; the others wait in their files\n", keep, H);

    FILE *const pass_log = fopen((out + ".passes").c_str(), "w"); double clock_was[16]; for (int k = 0; k < 16; k++) clock_was[k] = e.clock[k];
    const double t_run = now(); long passes = 0, rows_done = 0, generated = 0, prompt_rows = 0, copied_rows = 0, gen_rows = 0, waits = 0; std::vector<long> window_n; std::vector<double> ms_by_rows(2 * (MAX_POS + 1), 0); std::vector<long> n_by_rows(2 * (MAX_POS + 1), 0);      // [the engine's sweep, lean.h's][rows]
    bool loaded = false;
    const auto pending = [&](int r) { return slot[r].live ? (int)slot[r].toks.size() - S.n_ctx[r] : 0; };
    const auto common = [&](int a, int b, int limit) { const auto &x = slot[a].toks, &y = slot[b].toks; return agree(x.data(), y.data(), std::min(limit, (int)std::min(x.size(), y.size()))); };
    // Compact: the banker's rule in place of the count of whole lengths further down. A request may take memory (start, grow by a chunk or a ring unit, copy slots of
    // another) only if afterwards there is still an order in which every running request can reach its whole length, one after the other,
    // each with what is free then and what the ones before it gave back. So the keys and values never pass the budget and no request waits for
    // ever, yet requests need not all fit at their whole lengths at one time: most end before their limit, and they do not end together.
    // A request that may not take what its next rows need sits out the pass.
    struct Hold { size_t rem, has; };                                   // of a running request: the most that it will yet take, and what its end gives back
    const bool banker = compact && !engine_pass; std::vector<Hold> st(RT, Hold{0, 0}); std::vector<char> paused(RT, 0); size_t planned = 0; long sat_out = 0;
    const auto hold = [&](int x) {
        const Job &j = jobs[slot[x].job]; const int u0 = std::max(S.nend[x], S.nfirst[x]); Hold h = {(size_t)std::max(0, units_of(j) - u0) * sz.unear, (size_t)std::max(0, S.nend[x] - S.nfirst[x]) * sz.unear};
        for (int c = S.n_ctx[x] / 32; c < chunks_of(j); c++) if (S.chunk[x][c] < 0) h.rem += sz.full;
        for (int c = S.low[x]; c < (S.n_ctx[x] + 31) / 32; c++) { const int f = S.chunk[x][c]; if (f >= 0 && S.ref[f] == 1 && S.whole[f]) h.has += sz.full; }
        return h;
    };
    const auto refresh = [&] { planned = paging ? S.used - doc_now + doc_reserve : S.used; for (int x = H; x < RT; x++) st[x] = slot[x].live ? hold(x) : Hold{0, 0}; };      // --resident: the places of the documents count as full, whichever documents are in them
    const auto safe = [&] {
        std::vector<std::pair<size_t, size_t>> v; for (int x = H; x < RT; x++) if (slot[x].live) v.push_back({st[x].rem, st[x].has});
        std::sort(v.begin(), v.end()); size_t avail = S.budget - std::min(S.budget, planned);
        for (const auto &p : v) { if (p.first > avail) return false; avail += p.second; }
        return true;
    };
    const auto grant = [&](int x, size_t g) {                           // request x takes g bytes more, if that leaves a safe state
        if (!g) return true;
        if (g > st[x].rem || planned + g > S.budget) return false;
        st[x].rem -= g; st[x].has += g; planned += g; if (safe()) return true;
        st[x].rem += g; st[x].has -= g; planned -= g; return false;
    };
    const auto growth = [&](int x, int n, int len) {                    // what rows n .. n + len - 1 of request x take: ring units and chunks that it does not have
        size_t g = (size_t)std::max(0, (n + len - 1) / 64 + 1 - std::max(S.nend[x], S.nfirst[x])) * sz.unear;
        for (int c = n / 32; c <= (n + len - 1) / 32; c++) if (S.chunk[x][c] < 0) g += sz.full;
        return g;
    };
    // How much of the tokens t, but for the last of them, another request has already computed and can give, beyond the first `from`, and which request:
    // the row of the last known token is never taken from another request, it gives the logits.
    const auto donor = [&](int r, const std::vector<int> &t, int from, int &who) {
        int best = from; who = -1;
        for (int d = 0; d < RT; d++) if (d != r && slot[d].live) {
            if (d < H && r >= H && jobs[slot[r].job].doc >= 0 && jobs[slot[r].job].doc != d) continue;      // its own document, also when another one has the same tokens
            if (compact && d >= H && (r < 0 || S.via[r] < 0 || S.via[r] != S.via[d])) continue;      // compact: a request gives only to a request on the same document
            const int l = agree(t.data(), slot[d].toks.data(), std::min(S.n_ctx[d], (int)t.size() - 1)); if (l > best && S.can_give(d, from, l)) best = l, who = d;
        }
        return best;
    };
    const auto take = [&](int r) {                                      // request r gets what another one has of its tokens
        if (!share || pending(r) <= 1) return;
        int d; const int from = S.n_ctx[r], best = donor(r, slot[r].toks, from, d);
        if (banker && d >= H && !grant(r, (size_t)std::max(0, (best + 63) / 64 - std::max(S.nend[r], S.nfirst[r])) * sz.unear + (best % 32 && S.chunk[r][best / 32] < 0 ? sz.full : 0))) return;      // not now (a document was granted when the job started)
        if (d >= 0) { S.share(d, r, from, best); slot[r].copied += best - from; copied_rows += best - from; if (d >= H && best / 32 > from / 32) slot[r].mixed = true; }      // mixed: it maps a whole chunk of another job
    };
    // The next job starts if the keys and values of its whole length are certain to fit beside those of the running requests at their whole lengths.
    // Short contexts: a whole chunk of tokens that two requests have in common is held once, one of the two computes it and the other maps it,
    // whichever starts first, so the count is that of the different chunks. (A request never takes the row of its last prompt token.)
    // Long contexts: what is held now, what every running request will yet write, and what the new job will write beyond the positions that
    // it can take now. Of the chunks in its window a request counts those that are not whole already for its own sake; a request that
    // took positions from another job counts its whole window, because that job may move on and leave those chunks to it.
    const auto fits = [&](const Job &extra) {
        if (engine_pass) return true;
        if (lng) {
            size_t need = S.used;
            for (int x = H; x < RT; x++) if (slot[x].live) {
                const int held = (S.n_ctx[x] + 31) / 32, all = chunks_of(jobs[slot[x].job]), own = all - held; int alone = 0; for (int j = S.low[x]; j < held; j++) alone += S.needs[x][j] && S.live[S.chunk[x][j]] == 1;
                need += cost(compact ? units_of(jobs[slot[x].job]) - S.nend[x] : own, (slot[x].mixed ? S.WIN : std::min(own + alone, S.WIN)) - alone);
            }
            int d; const int got = share ? donor(-1, extra.prompt, 0, d) : (d = -1, 0), all = chunks_of(extra), own = all - got / 32;
            return need + cost(compact ? units_of(extra) - got / 64 : own, d >= H ? S.WIN : std::min(own, S.WIN)) <= S.budget;
        }
        struct Item { const std::vector<int> *t; int chunks, last; }; std::vector<Item> all; long total = 0;      // last: rows at its end that it does not take from another
        for (int h = 0; h < H; h++) all.push_back({&docs[h], ((int)docs[h].size() + 31) / 32, 0});
        for (int x = H; x < RT; x++) if (slot[x].live) all.push_back({&jobs[slot[x].job].prompt, chunks_of(jobs[slot[x].job]), 1});
        all.push_back({&extra.prompt, chunks_of(extra), 1});
        for (size_t i = 0; i < all.size(); i++) {
            const auto &a = *all[i].t; int best = 0;
            if (share) for (size_t k = 0; k < i; k++) { const auto &b = *all[k].t; best = std::max(best, agree(a.data(), b.data(), std::min((int)a.size() - all[i].last, (int)b.size() - all[k].last))); }
            total += all[i].chunks - best / 32;
        }
        return (size_t)total * S.FULLB <= S.budget;
    };
    // --chain: copied drafts. Of every document, the end of every run of three tokens, sorted by the three tokens and then by the place (copies of a
    // document share the list). A proposal for a request: among the earlier places where its last three tokens stand (the last 64 in the document, and
    // all in its own text), the one where the most tokens before them agree too (up to 48), the latest of those; the tokens that followed it there.
    std::vector<std::vector<std::pair<uint64_t, int>>> grams(H); std::vector<int> grams_of(H, -1);
    const auto key3 = [](const int *t) { return (uint64_t)(uint32_t)t[0] << 42 | (uint64_t)(uint32_t)t[1] << 21 | (uint32_t)t[2]; };
    if (chain) for (int h = 0; h < H; h++) {
        for (int g = 0; g < h && grams_of[h] < 0; g++) if (doc_files[g] == doc_files[h]) grams_of[h] = grams_of[g];
        if (grams_of[h] >= 0) continue;
        grams_of[h] = h; auto &v = grams[h]; const auto &d = docs[h]; v.reserve(d.size());
        for (int e = 3; e <= (int)d.size(); e++) v.push_back({key3(d.data() + e - 3), e});
        std::sort(v.begin(), v.end());
    }
    const auto propose = [&](const std::vector<int> &t, int doc, int most, std::vector<int> &out, int &match) {
        out.clear(); match = 0; const int c = (int)t.size(), nd = doc >= 0 ? (int)docs[doc].size() : 0; if (c < 4 || most <= 0) return;
        const int *const x = t.data(); const uint64_t k = key3(x + c - 3); int at = -1;
        const auto look = [&](int e) { int m = 3; while (m < 48 && e - m - 1 >= 0 && x[e - m - 1] == x[c - m - 1]) m++; if (m > match || (m == match && e > at)) match = m, at = e; };
        if (doc >= 0) {
            const auto &v = grams[grams_of[doc]]; auto lo = std::lower_bound(v.begin(), v.end(), std::make_pair(k, 0)), hi = std::lower_bound(v.begin(), v.end(), std::make_pair(k + 1, 0));
            if (hi - lo > 64) lo = hi - 64;
            for (; lo != hi; ++lo) look(lo->second);
        }
        for (int e = std::max(nd + 1, 3); e < c; e++) if (x[e - 1] == x[c - 1] && x[e - 2] == x[c - 2] && x[e - 3] == x[c - 3]) look(e);
        for (int i = 0; at >= 0 && i < most && at + i < c && !is_stop(x[at + i]); i++) out.push_back(x[at + i]);
    };
    long chain_rows = 0, chain_kept = 0, chain_passes = 0;              // rows computed for copied tokens, those of them that counted, passes with any
    // What a pass of M rows takes at 127K tokens of context, in ms, on the host of README Part 13.9: the weight sweep works in steps of 16 rows.
    const auto pass_cost = [](int M) { return M <= 16 ? 330 + 6.0 * (M - 1) : M <= 32 ? 505 + 14.0 * (M - 17) : M <= 64 ? 950 + 14.0 * (M - 33) : 1620 + 14.0 * (M - 65); };
    double disk_ms = 0, speed = 1;                                      // what the disk needs for the weights of a pass (the time of the passes that waited for it), and this run's passes against pass_cost
    // The job that starts next, of those that can: with --resident its document is in memory and not about to leave. --order list: the first of
    // the list. --order drain: with --resident a job of the document that has been in memory longest, so that this document runs out of jobs
    // while the other ones still have some and the next document comes in beside a document that is still full; and of these (or of all jobs,
    // without --resident) the one with the highest limit of tokens, so that the requests that are left at the end are short ones.
    const auto before = [&](int a, int b) {
        const Job &x = jobs[a], &y = jobs[b];
        if (paging && x.doc != y.doc) return since[x.doc] != since[y.doc] ? since[x.doc] < since[y.doc] : x.doc < y.doc;
        return x.n_new != y.n_new ? x.n_new > y.n_new : a < b;
    };
    const auto pick = [&] {
        while (low_job < jobs.size() && begun[low_job]) low_job++;
        int best = -1;
        for (size_t i = low_job; i < jobs.size(); i++) if (!begun[i] && (!paging || (here[jobs[i].doc] && !closing[jobs[i].doc]))) {
            if (!drain) return (int)i;
            if (best < 0 || before((int)i, best)) best = (int)i;
        }
        return best;
    };
    const auto start = [&](int r) {
        const int next_job = pick(); if (next_job < 0) return false;
        const Job &j = jobs[next_job];
        if (banker) {                                                   // as if it ran: the state with it must be safe, also after what it takes of its document's last unit and chunk at once
            refresh(); const int d = j.d; slot[r].live = true; st[r] = {(size_t)(units_of(j) - d / 64) * sz.unear + (size_t)(chunks_of(j) - d / 32) * sz.full, 0};
            const bool ok = safe() && grant(r, (d % 64 ? sz.unear : 0) + (d % 32 ? sz.full : 0)); slot[r].live = false; if (!ok) return false;
        } else if (!fits(j)) return false;
        Slot &s = slot[r]; s = Slot(); s.live = true; s.job = next_job; begun[next_job] = 1; n_begun++; s.toks.reserve(j.n_prompt + j.n_new + 1); if (banker) s.toks = docs[j.doc]; s.toks.insert(s.toks.end(), j.prompt.begin(), j.prompt.end()); s.n_in = (int)s.toks.size(); s.smp.greedy = j.greedy; s.smp.seed(j.seed); s.t0 = now(); active++;
        if (engine_pass && !import.empty()) {                          // the saved context again: the last job wrote over its rings, and over its units if it went past a multiple of 512
            if (!gx_load(&e, im.dir.c_str(), loaded ? 1 : 0)) die("the engine does not take the saved context:", im.dir.c_str());
            loaded = true; S.n_ctx[r] = im.n; s.copied = im.n; copied_rows += im.n;
        }
        take(r); return true;
    };
    while (true) {
        // --resident: a document that waits outside with jobs comes in when there is a place: a free one, or that of a document which no request uses and
        // which has no job left (or whose turn is over). The one that has waited longest comes first. --turn: of the documents whose time is up, one at a
        // time stops taking jobs, so that the others in memory fill the requests while it runs dry.
        if (paging) {
            std::vector<int> live_on(H, 0), waiting(H, 0), first_wait(H, INT_MAX), outside; bool one_closing = false;
            for (int x = H; x < RT; x++) if (slot[x].live) live_on[jobs[slot[x].job].doc]++;
            while (low_job < jobs.size() && begun[low_job]) low_job++;
            for (size_t i = low_job; i < jobs.size(); i++) if (!begun[i]) { const int h = jobs[i].doc; if (!waiting[h]++) first_wait[h] = (int)i; }
            for (int h = 0; h < H; h++) { if (!here[h] && waiting[h]) outside.push_back(h); one_closing |= here[h] && closing[h]; }
            std::sort(outside.begin(), outside.end(), [&](int a, int b) { return left_at[a] != left_at[b] ? left_at[a] < left_at[b] : first_wait[a] < first_wait[b]; });
            if (turn > 0 && !outside.empty() && !one_closing) {
                int oldest = -1; for (int h = 0; h < H; h++) if (here[h] && now() - since[h] > turn && (oldest < 0 || since[h] < since[oldest])) oldest = h;
                if (oldest >= 0) closing[oldest] = 1;
            }
            for (int h : outside) {
                int place = n_here < keep ? -2 : -1;
                for (int x = 0; x < H && place == -1; x++) if (here[x] && !live_on[x] && (!waiting[x] || closing[x])) place = x;
                if (place == -1) break;
                const double t0 = now(); if (place >= 0) leave(place);
                arrive(h); fprintf(stderr, "%.1f s: document %d comes into memory in %.2f s%s\n", now() - t_run, h, now() - t0, place >= 0 ? (", in place of document " + std::to_string(place)).c_str() : "");
            }
        }
        for (int r = H; r < RT; r++) if (!slot[r].live && !start(r)) { waits += pick() >= 0; break; }      // (a job whose document is not in memory waits for that, not for memory)
        if (!active) { if (n_begun < jobs.size()) die("--kv-gb is too small for", jobs[pick() < 0 ? low_job : pick()].tag.c_str()); break; }
        // 1. what another request has already computed of this one's tokens is shared
        if (banker) refresh();
        for (int r = H; r < RT; r++) take(r);
        if (banker) {                                                   // who may take what its rows of this pass need: those nearest to their end first
            refresh(); std::vector<int> order; for (int r = H; r < RT; r++) if ((paused[r] = 0, slot[r].live)) order.push_back(r);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return st[a].rem != st[b].rem ? st[a].rem < st[b].rem : a < b; });
            for (int r : order) if (!grant(r, growth(r, S.n_ctx[r], pending(r) == 1 ? 1 : std::min(pending(r), rows)))) paused[r] = 1, sat_out++;
        }
        // 2. rows: one for every request that is generating, the rest for prompts. Of the requests whose next tokens are the same, one computes them
        // (the lowest number; after the sharing above they have equally many) and the others wait for its keys and values.
        std::vector<std::pair<int, std::vector<int>>> runs; std::vector<uint8_t> need; std::vector<int> owner; int M = 0;
        for (int r = H; r < RT; r++) if (pending(r) == 1 && !paused[r]) { runs.push_back({r, {slot[r].toks.back()}}); M++; }
        const int n_gen_runs = (int)runs.size(); gen_rows += M;
        for (int r = H; r < RT && M < rows; r++) if (pending(r) > 1 && !paused[r]) {
            bool wait = false;
            if (share) for (int d = H; d < r && !wait; d++) if (pending(d) > 1 && !paused[d] && S.n_ctx[d] == S.n_ctx[r] && common(r, d, (int)slot[r].toks.size() - 1) > S.n_ctx[r]) wait = true;
            if (wait) continue;
            int len = std::min(pending(r), rows - M); const auto &t = slot[r].toks;
            if (engine_pass && compact) len = std::min(len, far_::FAR - S.n_ctx[r] % far_::FAR);      // no row beyond the next multiple of 512, where the engine moves 512 slots to 8 bits
            runs.push_back({r, std::vector<int>(t.begin() + S.n_ctx[r], t.begin() + S.n_ctx[r] + len)}); M += len;
        }
        // 2b. copied drafts for the requests that are generating, in the rows that are left: best first by the chance that a row counts
        if (chain && n_gen_runs && M < rows) {
            struct Cand { float p; int u, k; }; std::vector<Cand> cands; std::vector<std::vector<int>> prop(n_gen_runs); std::vector<int> len(n_gen_runs, 0);
            for (int u = 0; u < n_gen_runs; u++) {
                const Slot &s = slot[runs[u].first]; const Job &j = jobs[s.job]; int match;
                propose(s.toks, j.doc, std::min(chain, j.n_new - s.n_gen - 1), prop[u], match);      // no row for a token beyond the length of the reply
                float p = match >= 6 ? 0.88f : match >= 4 ? 0.7f : 0.5f;
                for (size_t k = 0; k < prop[u].size(); k++, p *= 0.88f) cands.push_back({p, u, (int)k});
            }
            std::stable_sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.p > b.p; });
            // Up to 16 rows a row is nearly free, from 17 to 32 it costs about half of what a token costs on average, and a 17th or a 33rd row costs
            // a whole step of the sweep. A pass that would end before the disk has brought its weights has time for more: up to the width that
            // takes as long as the disk does, a row is free.
            const int band = M <= 16 ? 16 : M <= 32 ? 32 : M; int free_now = 0, total = M;
            for (int m = M + 1; m <= rows && speed * pass_cost(m) <= 0.95 * disk_ms; m++) free_now = m;
            for (const Cand &c : cands) {
                if (total >= rows) break;
                if (c.p < (total < free_now || total < std::min(band, 16) ? chain_low : total < band ? chain_p : 2.0)) break;
                if (c.k == len[c.u]) len[c.u]++, total++;                   // (a chain has no gaps: its rows come in their order)
            }
            for (int u = 0; u < n_gen_runs; u++) if (len[u]) {
                const int r = runs[u].first;
                if (banker && !grant(r, growth(r, S.n_ctx[r], 1 + len[u]) - growth(r, S.n_ctx[r], 1))) continue;      // the memory of its rows, by the same rule as every other
                runs[u].second.insert(runs[u].second.end(), prop[u].begin(), prop[u].begin() + len[u]); M += len[u]; chain_rows += len[u];
            }
        }
        std::vector<uint8_t> last_gives(runs.size(), 0);                    // a prompt's run: its last row is the row of the last known token
        for (size_t u = 0; u < runs.size(); u++) {
            const int r = runs[u].first, len = (int)runs[u].second.size(); last_gives[u] = S.n_ctx[r] + len == (int)slot[r].toks.size();
            for (int k = 0; k < len; k++) { need.push_back((int)u < n_gen_runs || (k == len - 1 && last_gives[u])); if (need.back()) owner.push_back(r); }
        }
        if (!M) die("no rows to compute");
        if (which_sweep == 2) S.sw = passes % 2 ? ::sweep : lean::sweep;       // every other pass with the engine's sweep: the two are timed inside one run, on the same rows a pass apart
        const int kind = S.sw == ::sweep ? 0 : 1; const double t0 = now();
        S.forward(runs, need, tok.data(), id.data(), z.data(), engine_pass);       // which rows count is said below
        const double ms = (now() - t0) * 1e3; passes++; rows_done += M; ms_by_rows[kind * (MAX_POS + 1) + M] += ms; n_by_rows[kind * (MAX_POS + 1) + M]++;
        double part_ms[16]; for (int k = 0; k < 16; k++) part_ms[k] = (e.clock[k] - clock_was[k]) * 1e3, clock_was[k] = e.clock[k];
        // --chain: a pass that waited for the disk took as long as the disk needs for a pass; that time is forgotten slowly while no pass waits (the disk's
        // speed moves). A pass that did not wait says how fast this run's passes are.
        if (chain) {
            if (part_ms[13] > 20) disk_ms = disk_ms > 0 ? 0.7 * disk_ms + 0.3 * ms : ms;
            else { disk_ms *= 0.98; if (part_ms[13] < 5) speed = 0.9 * speed + 0.1 * std::min(2.0, std::max(0.5, ms / pass_cost(M))); }
        }
        const long generated_was = generated; const long kept_was = chain_kept;
        // 3. the next token of every request whose last known token was in the pass. A request with copied rows: while the token that came is the one
        // that its next row was computed for, that row counts as well and gives the token after it; the first row that was computed for another token is
        // dropped with all after it, and their positions are computed again in the next pass.
        size_t i = 0;
        for (size_t u = 0; u < runs.size(); u++) {
            const int r = runs[u].first, len = (int)runs[u].second.size(), gives = (int)u < n_gen_runs ? len : (int)last_gives[u]; int counted = len; bool ended = false;
            for (int k = 0; k < gives && !ended; k++) {
                Slot &s = slot[r]; const int *ids = id.data() + (i + k) * TOP; const float *raw = z.data() + (i + k) * TOP; float fin[TOP];
                for (int q = 0; q < TOP; q++) fin[q] = 20.0f * tanhf(raw[q] * (float)(0.19611613513818404 / 20.0));       // output multiplier and soft cap
                s.fps.push_back(fingerprint(ids, raw));
                const int t = s.smp.sample_sorted(ids, fin, TOP); s.toks.push_back(t); if (!s.n_gen++) s.t_first = now();
                generated++; const size_t w = (size_t)((now() - t_run) / 30); if (window_n.size() <= w) window_n.resize(w + 1, 0); window_n[w]++;
                if (k) chain_kept++;
                if (is_stop(t) || s.n_gen >= jobs[s.job].n_new) {
                    const Job &j = jobs[s.job]; const double t1 = now();
                    printf("%s: prompt %d tokens (%d shared), first token after %.1f s, %d tokens in %.1f s = %.2f tok/s; began %.1f s into the run\n", j.tag.c_str(), s.n_in, s.copied, s.t_first - s.t0, s.n_gen, t1 - s.t_first, s.n_gen > 1 ? (s.n_gen - 1) / (t1 - s.t_first) : 0.0, s.t0 - t_run);
                    FILE *f = fopen((out + "." + j.tag + ".tokens").c_str(), "wb"); if (!f) die("cannot write", out.c_str());
                    { std::vector<int32_t> all(s.toks.begin(), s.toks.end()); fwrite(all.data(), 4, all.size(), f); } fclose(f);
                    f = fopen((out + "." + j.tag + ".fp").c_str(), "wb"); fwrite(s.fps.data(), sizeof(Fp), s.fps.size(), f); fclose(f);
                    fflush(stdout); prompt_rows += s.n_in - s.copied; active--; S.release(r); s = Slot(); ended = true;      // the top of the loop fills the slot again
                } else if (k + 1 < gives && t != runs[u].second[k + 1]) { counted = k + 1; break; }
            }
            i += gives; if (!ended && !engine_pass) S.commit(r, counted);
        }
        chain_passes += chain_kept > kept_was;
        if (pass_log) {                                                 // one line a pass: when it ended, its rows, those that give logits, ms, thread 0's ms in the parts of the engine's clock, the tokens that the pass gave
            fprintf(pass_log, "%.2f %d %zu %.0f ", now() - t_run, M, owner.size(), ms); for (int k = 0; k < 16; k++) fprintf(pass_log, " %.0f", part_ms[k]);
            fprintf(pass_log, "  %ld\n", generated - generated_was); fflush(pass_log);
        }
    }
    const double wall = now() - t_run;
    printf("TOTAL %zu jobs through %d requests, passes of up to %d rows: %ld tokens in %.1f s = %.2f tokens per second with all prompt work (%ld prompt rows computed, %ld taken from another request)\n",
           jobs.size(), R, rows, generated, wall, generated / wall, prompt_rows, copied_rows);
    printf("TOTAL %ld passes, %.1f rows per pass (%.1f of them generate), %.0f ms per pass, %.1f rows per second\n", passes, (double)rows_done / passes, (double)gen_rows / passes, wall * 1e3 / passes, rows_done / wall);
    if (chain) printf("TOTAL copied drafts: %ld rows for tokens that stood after an earlier place of the same text, %ld of them counted (%.0f%%); %ld passes gave more than one token to a request\n", chain_rows, chain_kept, chain_rows ? 100.0 * chain_kept / chain_rows : 0.0, chain_passes);
    if (paging) printf("TOTAL documents: %d in memory at a time of %d; a document came in from its file %ld times, %.1f s in all\n", keep, H, comings, t_comings);
    printf("TOTAL keys and values: at most %.3f GB in use of %.3f GB; a job waited for memory before %ld passes, requests sat out %ld passes; at the end %.3f GB counted and %.3f GB in the file\n", S.peak / 1e9, budget / 1e9, waits, sat_out, S.used / 1e9, S.in_file() / 1e9);
    printf("TOTAL tokens per second in 30 s windows:"); for (size_t i = 0; i < window_n.size(); i++) printf(" %.1f", window_n[i] / std::min(30.0, wall - 30.0 * i)); printf("\n");
    for (int kind = 0; kind < 2; kind++) {
        const long *n = n_by_rows.data() + kind * (MAX_POS + 1); const double *ms = ms_by_rows.data() + kind * (MAX_POS + 1); long all = 0; for (int m = 1; m <= MAX_POS; m++) all += n[m];
        if (!all) continue;
        printf("passes by rows, %s (rows: count, ms):", kind ? "sweep of lean.h for 17 to 32 rows" : "the engine's sweep"); for (int m = 1; m <= MAX_POS; m++) if (n[m]) printf(" %d: %ld, %.0f;", m, n[m], ms[m] / n[m]); printf("\n");
    }
    static const char *const part[16] = {"embed", "norm+quant", "sweep q g k v", "barrier", "attention, global layers", "sweep o", "sweep gate up", "sweep down", "head", "", "", "", "", "waiting for the disk", "attention, local layers", ""};
    printf("seconds of thread 0:"); for (int k = 0; k < 16; k++) if (e.clock[k] > 0) printf(" %s %.1f;", part[k], e.clock[k]); printf("\n");
    fflush(stdout);
    _exit(0);                                                            // the engine's threads never end
}
