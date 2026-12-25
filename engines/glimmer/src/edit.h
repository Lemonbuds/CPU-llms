// Changing a long context without reading it again. Included by engine.cpp after struct Engine; context.py is the Python side.
//
// What makes it possible. The 13 global layers have no position in their keys: a stored slot is the same wherever it stands, so slots can be removed,
// moved and put between others. The 39 local layers and the drafter see 2,048 positions and turn their keys by the position (RoPE), which only
// counts as a difference between two positions: their keys and values of all positions go to a file as they are made (the tier), and any 2,048 of them
// can be brought back, turned by the number of positions that they have moved.
//
// Global layers. All calls work on the 8-bit units in the order of the text. gx_flat rounds the newest slots, which the engine keeps in BF16 until 512
// are full, to 8 bits now; gx_slots_move moves slots; gx_place makes position n the end of the context and gives the engine its newest slots back in
// BF16. Slots above the end of the context ("parked") are not seen by any pass, so a text can be read in the middle while what follows it waits above.
//
// Local layers. gx_tier_write appends a chunk of the ring (32 positions, all heads) to a file; gx_tier_read fills the ring for the positions before a
// place from such chunks, slot by slot.
#pragma once

namespace edit {
enum { CHUNK = 32 };
static int local_heads(const Engine &e) { return (int)((e.stride_l + 32 * HD) / (64 * HD)) - 1; }
static size_t chunk_bytes(const Engine &e) { return e.stride_l * 2; }
// One slot of one head in a chunk of the ring: keys [slot / 16][pair of dims][slot % 16][2], values [slot / 2][dim][slot % 2], as kv_put writes them.
static inline void slot_get(const uint16_t *head, int s, uint16_t *k, uint16_t *v) {
    const uint16_t *p = head + (s / 16) * K16 + 2 * (s % 16), *q = head + 32 * HD + (s / 2) * V2 + s % 2;
    for (int i = 0; i < HD / 2; i++, p += 32) memcpy(k + 2 * i, p, 4);
    for (int i = 0; i < HD; i++) v[i] = q[2 * i];
}
static inline void slot_put(uint16_t *head, int s, const uint16_t *k, const uint16_t *v) {
    uint16_t *p = head + (s / 16) * K16 + 2 * (s % 16), *q = head + 32 * HD + (s / 2) * V2 + s % 2;
    for (int i = 0; i < HD / 2; i++, p += 32) memcpy(p, k + 2 * i, 4);
    for (int i = 0; i < HD; i++) q[2 * i] = v[i];
}
// A key that was turned for position p becomes the key for position p + by: dims i and i + 64 turn together, as in Engine::rope.
static inline void turn(uint16_t *k, const float *c, const float *s) {
    alignas(64) float x[HD], y[HD];
    for (int i = 0; i < HD; i += 16) _mm512_store_ps(x + i, far_::wide(_mm256_loadu_si256((const __m256i *)(k + i))));
    for (int i = 0; i < 64; i += 16) {
        const __m512 u = _mm512_load_ps(x + i), v = _mm512_load_ps(x + i + 64), C = _mm512_loadu_ps(c + i), S = _mm512_loadu_ps(s + i);
        _mm512_store_ps(y + i, _mm512_fmsub_ps(u, C, _mm512_mul_ps(v, S))); _mm512_store_ps(y + i + 64, _mm512_fmadd_ps(v, C, _mm512_mul_ps(u, S)));
    }
    for (int i = 0; i < HD; i += 32) _mm512_storeu_si512(k + i, far_::bf16(y + i));
}

// ---- the 8-bit slots of the global layers
template <class F> static void heads(Engine &e, F &&f) {                           // f(cache) for every key/value head of the global layers, on four threads
    e.layout(false);                                                              // the functions here know units of bytes only; the next pass changes them again if it has to
    std::vector<far_::Cache *> all; for (Layer &a : e.L) if (!a.local) for (far_::Cache &c : a.far) all.push_back(&c);
    std::atomic<size_t> next{0}; Engine::parallel([&] { for (size_t i; (i = next++) < all.size();) f(*all[i]); });
}
static inline void slot8_copy(const int8_t *from, int s, int8_t *to, int d) {      // one slot from a unit to a unit
    for (int i = 0; i < HD; i += 4) memcpy(to + far_::key_place(d, i), from + far_::key_place(s, i), 4);
    for (int i = 0; i < HD; i++) to[far_::value_place(d, i)] = from[far_::value_place(s, i)];
}
static inline void slot8_floats(const far_::Cache &c, int slot, float *k, float *v) {      // what a slot stands for: the key with its mean, the value
    const int8_t *u = c.units + (size_t)(slot / far_::SLOTS) * far_::UNIT; const int s = slot % far_::SLOTS;
    for (int i = 0; i < HD; i++) k[i] = u[far_::key_place(s, i)] / c.grid.k[i] + c.grid.mean[i], v[i] = u[far_::value_place(s, i)] / c.grid.v[i];
}
static inline float bf16_float(uint16_t x) { const uint32_t bits = (uint32_t)x << 16; float f; memcpy(&f, &bits, 4); return f; }
static inline void ring_floats(const far_::Cache &c, int slot, float *k, float *v) {       // a slot of the BF16 ring; the key without its mean
    const int s = slot % c.ring; const uint16_t *p = c.keys + (size_t)(s / far_::SLOTS) * far_::HALF + s % far_::SLOTS;
    for (int i = 0; i < HD; i++, p += far_::SLOTS) k[i] = bf16_float(*p) - c.grid.mean[i];
    for (int i = 0; i < HD; i++) v[i] = bf16_float(c.values[(size_t)s * HD + i]);
}
static void reround(const far_::Cache &c, int from, int to, const float *change, const std::vector<int> &dims) {       // slots [from, to) to a grid that is `change` times the old one
    for (int slot = from; slot < to; slot++) { int8_t *u = c.units + (size_t)(slot / far_::SLOTS) * far_::UNIT; const int s = slot % far_::SLOTS;
        for (int i : dims) { int8_t &b = u[i < HD ? far_::key_place(s, i) : far_::value_place(s, i - HD)]; b = (int8_t)lrintf(b * change[i]); } }
}
}

extern "C" {
// n_ctx, n_draft, draft_lo, high, feat0, border, coarse, fresh, ring, rope_shift, local heads, bytes of a chunk of the ring, cap, window
void gx_state(Engine *e, long long *out) {
    const long long s[14] = {e->n_ctx, e->n_draft, e->draft_lo, e->high, e->feat0, e->border, e->coarse, e->fresh, e->ring, e->rope_shift, edit::local_heads(*e), (long long)edit::chunk_bytes(*e), e->cap, e->window};
    memcpy(out, s, sizeof s);
}
// The end of the context is position n. The drafter has the positions [draft_lo, n_draft) or, with n_draft < 0, nothing. shift: what is added to a position
// before the local layers turn keys and queries by it.
void gx_set(Engine *e, int n, int n_draft, int draft_lo, int shift) {
    e->n_ctx = e->high = e->feat0 = n; e->rope_shift = shift;
    if (n_draft < 0) e->n_draft = e->draft_lo = n; else e->n_draft = n_draft, e->draft_lo = draft_lo;
}
void gx_shift(Engine *e, int shift) { e->rope_shift = shift; }
void gx_window(Engine *e, int w) { e->window = w; }                                   // for tests: the local layers see so many positions
// ---- the tier of the local layers
// Chunk `chunk` of the ring (positions 32 chunk ..) to the file at `at`.
void gx_tier_write(Engine *e, const char *path, long long at, int chunk) {
    file_io(path, e->kv_l + (size_t)(chunk % (e->ring / 32)) * e->stride_l, at, edit::chunk_bytes(*e), true);
}
// Fills the ring for positions first .. first + count - 1. Position first + j comes from slot[j] of the chunk at at[j]; its keys are turned by by[j] positions.
void gx_tier_read(Engine *e, const char *path, int count, const long long *at, const int *slot, const long long *by, int first) {
    const size_t bytes = edit::chunk_bytes(*e); const int H = edit::local_heads(*e), chunks = e->ring / 32;
    std::vector<int> start; for (int j = 0; j < count; j++) if (!j || at[j] != at[j - 1]) start.push_back(j);       // runs of positions from one chunk
    std::atomic<size_t> next{0}; const int fd = open(path, O_RDONLY); if (fd < 0) die("cannot open", path);
    Engine::parallel([&] {
        uint16_t *buf = (uint16_t *)aligned_alloc(4096, bytes); alignas(64) uint16_t k[HD], v[HD]; alignas(64) float c[64], s[64];
        for (size_t r; (r = next++) < start.size();) {
            const int j0 = start[r], j1 = r + 1 < start.size() ? start[r + 1] : count;
            for (size_t i = 0; i < bytes;) { const ssize_t got = pread(fd, (char *)buf + i, bytes - i, at[j0] + i); if (got <= 0) die("cannot read", path); i += got; }
            for (int j = j0; j < j1; j++) {
                const int p = first + j; uint16_t *to = e->kv_l + (size_t)(p / 32 % chunks) * e->stride_l;
                if (by[j]) for (int i = 0; i < 64; i++) same::turn((float)by[j] * e->rope_f[i], c[i], s[i]);
                for (int h = 0; h < H; h++) { edit::slot_get(buf + (size_t)h * 64 * HD, slot[j], k, v); if (by[j]) edit::turn(k, c, s); edit::slot_put(to + (size_t)h * 64 * HD, p % 32, k, v); }
            }
        }
        free(buf);
    });
    system_::forget(fd, 0, 0); close(fd);
}
// ---- the slots of the global layers
// The grids of all heads: [head][k, v, mean][HD].
int gx_grids(Engine *e, float *out) { int n = 0; for (Layer &a : e->L) if (!a.local) for (far_::Cache &c : a.far) memcpy(out, &c.grid, sizeof c.grid), out += sizeof c.grid / 4, n++; return n; }      // returns the number of heads
// Slots [from, to) were rounded with the grids `old` (as gx_grids gave them) and no pass has seen them since: rounds them to the present grids.
void gx_reround(Engine *e, int from, int to, const float *old) {
    e->layout(false);
    std::vector<far_::Cache *> all; for (Layer &a : e->L) if (!a.local) for (far_::Cache &c : a.far) all.push_back(&c);
    std::atomic<size_t> next{0};
    Engine::parallel([&] { for (size_t h; (h = next++) < all.size();) {
        const far_::Grid &g = all[h]->grid, &o = *(const far_::Grid *)(old + h * sizeof(far_::Grid) / 4); float change[2 * HD]; std::vector<int> dims;
        for (int i = 0; i < HD; i++) { if (g.k[i] != o.k[i]) change[i] = g.k[i] / o.k[i], dims.push_back(i); if (g.v[i] != o.v[i]) change[HD + i] = g.v[i] / o.v[i], dims.push_back(HD + i); }
        if (dims.size()) edit::reround(*all[h], from, to, change, dims);
    } });
}
// The newest slots, [border, n_ctx), also to 8 bits (they stay in the BF16 ring as well). A number that does not fit makes its grid coarser, as in
// far_::age; then all older slots and the parked slots [parked, parked_end) follow, and there is no way back to what they were. After this every slot below
// n_ctx is in the units.
void gx_flat(Engine *e, int parked, int parked_end) {
    const int b = e->border, n = e->n_ctx; if (!e->compact) die("gx_flat needs the 8-bit cache"); std::atomic<bool> coarser{false};
    edit::heads(*e, [&](far_::Cache &c) {
        far_::Grid &g = c.grid; std::vector<float> x((size_t)2 * (n - b) * HD + 1); float *k = x.data(), *v = k + (size_t)(n - b) * HD; float top[2 * HD] = {}, change[2 * HD]; std::vector<int> dims;
        for (int s = b; s < n; s++) { float *a = k + (size_t)(s - b) * HD, *w = v + (size_t)(s - b) * HD; edit::ring_floats(c, s, a, w); for (int i = 0; i < HD; i++) top[i] = std::max(top[i], fabsf(a[i])), top[HD + i] = std::max(top[HD + i], fabsf(w[i])); }
        for (int i = 0; i < 2 * HD; i++) { float &s = i < HD ? g.k[i] : g.v[i - HD]; if (top[i] * s > 127) { const float next = 127 / ((i < HD ? 1.2f : 1.5f) * top[i]); change[i] = next / s; s = next; dims.push_back(i); } }
        if (dims.size()) edit::reround(c, 0, b, change, dims), edit::reround(c, parked, parked_end, change, dims), coarser = true;
        for (int s = b; s < n; s++) far_::put8(c.units + (size_t)(s / far_::SLOTS) * far_::UNIT, s % far_::SLOTS, k + (size_t)(s - b) * HD, v + (size_t)(s - b) * HD, g);
    });
    if (coarser) e->settle(b + Engine::FAR);
}
// 8-bit slots [from, from + count) to [to, to + count), in every head. The two ranges may overlap.
void gx_slots_move(Engine *e, int from, int to, int count) {
    if (from == to || count <= 0) return; if (std::max(from, to) + count > e->cap) die("no room to move slots");
    enum { S = far_::SLOTS, U = far_::UNIT };
    edit::heads(*e, [&](far_::Cache &c) {
        const auto one = [&](int i) { edit::slot8_copy(c.units + (size_t)((from + i) / S) * U, (from + i) % S, c.units + (size_t)((to + i) / S) * U, (to + i) % S); };
        if ((to - from) % S == 0 && count >= 2 * S) {                                 // whole units in one go, single slots at the two ends
            const int head = (S - from % S) % S, body = (count - head) / S * S;
            if (to < from) { for (int i = 0; i < head; i++) one(i); memmove(c.units + (size_t)((to + head) / S) * U, c.units + (size_t)((from + head) / S) * U, (size_t)body / S * U); for (int i = head + body; i < count; i++) one(i); }
            else { for (int i = count - 1; i >= head + body; i--) one(i); memmove(c.units + (size_t)((to + head) / S) * U, c.units + (size_t)((from + head) / S) * U, (size_t)body / S * U); for (int i = head - 1; i >= 0; i--) one(i); }
        } else if (to < from) for (int i = 0; i < count; i++) one(i);
        else for (int i = count - 1; i >= 0; i--) one(i);
    });
}
// Position n is the end of the context as far as the global layers go: the slots from the last multiple of 512 on go to the BF16 ring, where a pass
// expects them. All slots below n have to be in the units (gx_flat). The grids stay as they are.
void gx_place(Engine *e, int n) {
    const int b = n / Engine::FAR * Engine::FAR; if (!e->compact) die("gx_place needs the 8-bit cache");
    edit::heads(*e, [&](far_::Cache &c) { alignas(64) float k[HD], v[HD]; for (int s = b; s < n; s++) edit::slot8_floats(c, s, k, v), far_::put(c, s, k, v); });
    e->settle(e->border = b);
}
// ---- pieces of a context kept on disk, to be put into this or another context later
// Slots [from, from + count) of every head to the file at `at`: [slot][head][keys HD, values HD], 8 bits each. Their grids are those of gx_grids now.
void gx_slots_out(Engine *e, const char *path, long long at, int from, int count) {
    e->layout(false);
    std::vector<far_::Cache *> all; for (Layer &a : e->L) if (!a.local) for (far_::Cache &c : a.far) all.push_back(&c);
    std::vector<int8_t> x((size_t)all.size() * count * 2 * HD); std::atomic<size_t> next{0};
    Engine::parallel([&] { for (size_t h; (h = next++) < all.size();) for (int j = 0; j < count; j++) {
        const int8_t *u = all[h]->units + (size_t)((from + j) / far_::SLOTS) * far_::UNIT; const int s = (from + j) % far_::SLOTS; int8_t *o = &x[((size_t)j * all.size() + h) * 2 * HD];
        for (int i = 0; i < HD; i++) o[i] = u[far_::key_place(s, i)], o[HD + i] = u[far_::value_place(s, i)];
    } });
    file_io(path, x.data(), at, x.size(), true);
}
// The reverse, to slots [to, to + count): the numbers were rounded with the grids `old`. Where the present grid of a dimension is finer than the old one,
// it takes the old one, and the slots below `to` and the parked slots [parked, parked_end) follow; where it is coarser, the new slots are rounded to it.
void gx_slots_in(Engine *e, const char *path, long long at, int to, int count, const float *old, int parked, int parked_end) {
    e->layout(false);
    std::vector<far_::Cache *> all; for (Layer &a : e->L) if (!a.local) for (far_::Cache &c : a.far) all.push_back(&c);
    if (to + count > e->cap) die("no room for the slots"); std::vector<int8_t> x((size_t)all.size() * count * 2 * HD); file_io(path, x.data(), at, x.size(), false); std::atomic<size_t> next{0};
    Engine::parallel([&] { for (size_t h; (h = next++) < all.size();) {
        far_::Cache &c = *all[h]; far_::Grid &g = c.grid; const far_::Grid &o = *(const far_::Grid *)(old + h * sizeof(far_::Grid) / 4); float mine[2 * HD], theirs[2 * HD], shift[HD]; std::vector<int> dims; bool moved = false;
        for (int i = 0; i < 2 * HD; i++) {
            float &s = i < HD ? g.k[i] : g.v[i - HD]; const float t = i < HD ? o.k[i] : o.v[i - HD]; theirs[i] = 1;
            if (s > t) mine[i] = t / s, s = t, dims.push_back(i); else theirs[i] = s / t;
        }
        if (dims.size()) edit::reround(c, 0, to, mine, dims), edit::reround(c, parked, parked_end, mine, dims);
        for (int i = 0; i < HD; i++) shift[i] = (o.mean[i] - g.mean[i]) * g.k[i], moved |= shift[i] != 0;       // keys are kept without the mean of their grid
        for (int j = 0; j < count; j++) {
            int8_t *u = c.units + (size_t)((to + j) / far_::SLOTS) * far_::UNIT; const int s = (to + j) % far_::SLOTS; const int8_t *v = &x[((size_t)j * all.size() + h) * 2 * HD];
            for (int i = 0; i < HD; i++) u[far_::key_place(s, i)] = (int8_t)std::max(-127L, std::min(127L, lrintf(std::fma((float)v[i], theirs[i], shift[i])))), u[far_::value_place(s, i)] = (int8_t)lrintf(v[HD + i] * theirs[HD + i]);
        }
        (void)moved;
    } });
}
// For tests: slot `slot` of global head h as the numbers it stands for, from the units (where = 0) or the BF16 ring (1). k has its mean.
void gx_slot(Engine *e, int h, int slot, int where, float *k, float *v) {
    e->layout(false);
    std::vector<far_::Cache *> all; for (Layer &a : e->L) if (!a.local) for (far_::Cache &c : a.far) all.push_back(&c);
    const far_::Cache &c = *all[h]; if (!where) return edit::slot8_floats(c, slot, k, v);
    edit::ring_floats(c, slot, k, v); for (int i = 0; i < HD; i++) k[i] += c.grid.mean[i];
}
}
