// Packs the three-value matrices of Maple for maple.cpp. Reads a list of tensors on standard input (written by convert.py) and the GGUF file itself.
//
// A matrix of OUT rows and IN columns becomes OUT / 16 panels. A panel holds IN / 4 lanes, a lane the weights of 16 rows for 4 inputs, 64 bytes when
// unpacked: this is what VPDPBUSD and the tile products take. Five lanes share a line of 64 bytes, see trits.h. The scale of every row, FP16, comes first.
//
// The file: for every layer the attention (q, k, v of KV head 0, then of 1, 2 and 3; then the output matrix), then its 256 experts (gate, up, down).
#include "layout.h"
#include "trits.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static const uint8_t *file;
static std::map<std::string, size_t> at;                                          // name -> offset in the GGUF file

// One row of the GGUF type TQ2_0: blocks of 256 weights, 64 bytes and an FP16 scale. Byte m of a quarter of 32 bytes holds the weights m, m + 32, m + 64, m + 96.
static uint16_t unpack(const uint8_t *row, int n, uint8_t *w) {
    uint16_t scale = 0;
    for (int b = 0; b < n / 256; b++, row += 66, w += 256) {
        for (int j = 0; j < 2; j++) for (int m = 0; m < 32; m++) for (int k = 0; k < 4; k++) w[j * 128 + k * 32 + m] = row[j * 32 + m] >> 2 * k & 3;
        uint16_t s; memcpy(&s, row + 64, 2); if (b && s != scale) { fprintf(stderr, "a row with two scales\n"); exit(1); } scale = s;
    }
    return scale;
}
static void panel(const uint8_t *w, int in, uint8_t *out) {                        // w: [16][in]
    const int lanes = in / 4, lines = lines_of(in);
    for (int l = 0; l < lines; l++) for (int o = 0; o < 16; o++) for (int c = 0; c < 4; c++) {
        int code = 0, m = 1; for (int i = 0; i < 5; i++, m *= 3) { const int lane = 5 * l + i; code += m * (lane < lanes ? w[o * in + 4 * lane + c] : 1); }
        out[l * 64 + o * 4 + c] = trits::TABLES.code[code];
    }
}
static size_t tensor(const std::string &name) { auto i = at.find(name); if (i == at.end()) { fprintf(stderr, "no tensor %s\n", name.c_str()); exit(1); } return i->second; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: convert MODEL.gguf OUT < tensors.txt\n"); return 1; }
    std::string name; size_t off; while (std::cin >> name >> off) at[name] = off;
    const int f = open(argv[1], O_RDONLY); struct stat st; fstat(f, &st); file = (const uint8_t *)mmap(0, st.st_size, PROT_READ, MAP_SHARED, f, 0);
    const int o = open(argv[2], O_RDWR | O_CREAT | O_TRUNC, 0644); if (ftruncate(o, (off_t)LAYER * LAYERS)) return 1;
    std::atomic<int> next{0}; std::vector<std::thread> th; const int jobs = LAYERS * (EXPERTS / 16 + 1);
    for (int t = 0; t < 4; t++) th.emplace_back([&] {
        std::vector<uint8_t> w(16 * 2048), out(EXPERT > ATTENTION ? EXPERT : ATTENTION);
        // rows [from, from + n) of a tensor to panels at p, their scales to s
        const auto rows = [&](size_t base, int in, size_t from, int n, uint8_t *p, uint16_t *s) {
            const size_t bytes = in / 256 * 66;
            for (int i = 0; i < n; i += 16) { for (int r = 0; r < 16; r++) s[i + r] = unpack(file + base + (from + i + r) * bytes, in, &w[r * in]); panel(w.data(), in, p + (size_t)(i / 16) * panel_bytes(in)); }
        };
        for (int j; (j = next++) < jobs;) {
            const int layer = j / (EXPERTS / 16 + 1), part = j % (EXPERTS / 16 + 1); const std::string b = "blk." + std::to_string(layer) + "."; const size_t base = (size_t)LAYER * layer;
            if (!part) {
                uint16_t *s = (uint16_t *)out.data(); uint8_t *p = out.data() + ATT_SCALES;
                const size_t q = tensor(b + "attn_q.weight"), k = tensor(b + "attn_k.weight"), v = tensor(b + "attn_v.weight");
                for (int g = 0; g < KV_HEADS; g++) {
                    uint8_t *pg = p + (size_t)g * GROUP_ROWS / 16 * panel_bytes(D); uint16_t *sg = s + g * GROUP_ROWS;
                    rows(q, D, g * 4 * HD, 4 * HD, pg, sg); rows(k, D, g * HD, HD, pg + 4 * HD / 16 * panel_bytes(D), sg + 4 * HD); rows(v, D, g * HD, HD, pg + 5 * HD / 16 * panel_bytes(D), sg + 5 * HD);
                }
                rows(tensor(b + "attn_output.weight"), D, 0, D, p + (size_t)QKV_ROWS / 16 * panel_bytes(D), s + QKV_ROWS);
                if (pwrite(o, out.data(), ATTENTION, base) != ATTENTION) exit(1);
            } else for (int e = (part - 1) * 16; e < part * 16; e++) {
                uint16_t *s = (uint16_t *)out.data(); uint8_t *p = out.data() + EXP_SCALES;
                rows(tensor(b + "ffn_gate_exps.weight"), D, (size_t)e * FF, FF, p, s); rows(tensor(b + "ffn_up_exps.weight"), D, (size_t)e * FF, FF, p + FF / 16 * panel_bytes(D), s + FF);
                rows(tensor(b + "ffn_down_exps.weight"), FF, (size_t)e * D, D, p + 2 * FF / 16 * panel_bytes(D), s + 2 * FF);
                if (pwrite(o, out.data(), EXPERT, base + ATTENTION + (size_t)e * EXPERT) != EXPERT) exit(1);
            }
        }
    });
    for (auto &t : th) t.join();
    printf("%.3f GB\n", (double)LAYER * LAYERS / 1e9); return 0;
}
