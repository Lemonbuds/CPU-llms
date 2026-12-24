// A context saved with the first 8-bit cache (a scale for every slot, up to commit 06352e0) -> one for the cache of far.h, as if the engine had read the text itself.
//   g++ -O3 -march=native -std=c++17 renew_context.cpp -o renew_context
//   renew_context OLD_DIR GRIDS NEW_DIR [BACK]        GRIDS: src/grids.bin; BACK: the engine's `back`, 0 if it is not given
// Keys and values are rounded a second time. The other files of the context do not change.
#include "../src/far.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
using namespace far_;
static FILE *file(const std::string &n, const char *mode) { FILE *f = fopen(n.c_str(), mode); if (!f) { perror(n.c_str()); exit(1); } return f; }
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const std::string from = argv[1], to = argv[3]; const int back = argc > 4 ? atoi(argv[4]) : 0; enum { CHUNK = 8448 };
    int s[13] = {}; FILE *f = file(from + "/state.bin", "rb"); if (fread(s, 4, 10, f) != 10 || s[0] != 0x676c696d || s[9] != CHUNK) { fprintf(stderr, "not a context of the first 8-bit cache\n"); return 1; }      // struct Saved of the engine
    fclose(f); const int n = s[1], cap = (s[8] + 63) & ~63, heads = s[7] / 4 * 2, fresh = (FAR + 2 * 96 + back + 63) & ~63; int coarse = 0;
    std::filesystem::create_directories(to); for (const char *x : {"local.bin", "features.bin", "tokens.npy"}) std::filesystem::copy_file(from + "/" + x, to + "/" + x, std::filesystem::copy_options::overwrite_existing);
    FILE *in = file(from + "/global.bin", "rb"), *grids = file(argv[2], "rb"), *units = file(to + "/global.bin", "wb"), *recent = file(to + "/recent.bin", "wb");
    const size_t chunks = (n + 31) / 32; std::vector<uint8_t> old(chunks * CHUNK); std::vector<int8_t> out((size_t)n / FAR * BLOCK * UNIT); std::vector<uint16_t> ring((size_t)2 * fresh * HD);
    for (int h = 0; h < heads; h++) {
        float p[6][HD]; if (fread(p, sizeof p, 1, grids) != 1) return 1;
        fseek(in, (long)(h * (size_t)(s[8] / 32) * CHUNK), SEEK_SET); if (fread(old.data(), 1, old.size(), in) != old.size()) return 1;
        Cache c; c.units = out.data(); c.keys = ring.data(); c.values = c.keys + (size_t)fresh * HD; c.ring = fresh; make_grid(c.grid, p[0], p[1], p[2], p[4], p[5]);
        for (int j = 0; j < n; j++) {
            const uint8_t *b = &old[(size_t)(j / 32) * CHUNK]; const int r = j % 32; float k[HD], v[HD], scale[64]; memcpy(scale, b + 8192, sizeof scale);
            for (int i = 0; i < HD; i++) k[i] = (int8_t)b[r / 16 * 2048 + i / 4 * 64 + r % 16 * 4 + i % 4] * scale[r], v[i] = (int8_t)b[4096 + r / 2 * 256 + 2 * i + r % 2] * scale[32 + r];
            put(c, j, k, v); if ((j + 1) % FAR == 0 && age(c, j + 1 - FAR)) coarse = std::max(coarse, j + 1);
        }
        fseek(units, (long)(h * (size_t)(cap / SLOTS) * UNIT), SEEK_SET); fwrite(out.data(), 1, out.size(), units);
        fseek(recent, (long)(h * sizeof(Grid)), SEEK_SET); fwrite(&c.grid, sizeof(Grid), 1, recent);
        fseek(recent, (long)(4096 * (heads * sizeof(Grid) / 4096 + 1) + h * ring.size() * 2), SEEK_SET); fwrite(ring.data(), 2, ring.size(), recent);
    }
    if (fclose(units) || fclose(recent)) { perror("write"); return 1; }
    s[0] = 0x676c6d32; s[8] = cap; s[9] = SLOTS << 20 | UNIT; s[10] = n / FAR * FAR; s[11] = coarse; s[12] = fresh; f = file(to + "/state.bin", "wb"); fwrite(s, 4, 13, f); fclose(f);
    printf("%d positions, %d heads; the grids changed for the last time at %d\n", n, heads, coarse);
}
