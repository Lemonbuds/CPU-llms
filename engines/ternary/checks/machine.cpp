// How fast is bonsai/ on this machine? No model is needed: this makes up one of the same sizes with four layers instead of 64 (650 MB in the memory, for a
// moment also on the disk), reads made-up words, and scales the times of the layers up. The first checksum, over the scores after every pass, has to be
// 9d1330f6a3b05ccf on every processor and system, with four threads and with eight: it says that the whole engine computes what it should. The second one
// is another with AMX than without.
//   g++ -O3 -march=native -std=c++17 -pthread -o machine machine.cpp && ./machine                  (-DTHREADS=8 for eight cores)
//   clang++ -O3 -mcpu=native -std=c++20 -o machine machine.cpp && ./machine                        (macOS)
// With -DLATE=200 the threads fall asleep again and again in the middle of their work, and the checksums have to be the same.
#define MODEL_LAYERS 4
#include "../bonsai/bonsai.cpp"

struct Random { uint64_t x = 88172645463325252ull; uint64_t next() { x ^= x << 13, x ^= x >> 7, x ^= x << 17; return x; } float number() { return (next() >> 40) * 0x1p-24f; } };
struct File { FILE *f; File(const std::string &path) { if (!(f = fopen(path.c_str(), "wb"))) die(("cannot write " + path).c_str()); } void put(const void *p, size_t n) { if (fwrite(p, 1, n, f) != n) die("the disk is full"); } ~File() { fclose(f); } };
static void matrix(File &f, Random &r, int rows, int in) {                        // random codes, all scales about 1 / 80
    std::vector<uint64_t> panel(panel_of(TRIPLE, in) / 8);
    for (int q = 0; q < panels_of(TRIPLE, rows); q++) {
        uint64_t *p = panel.data(); for (int g = 0; g < in / 128; g++, p += TRIPLE_LINES * 8) {
            for (int i = 0; i < 32; i++) p[i] = 0x2200220022002200ull | (r.next() & 0x00FF00FF00FF00FFull);
            for (int i = 32; i < TRIPLE_LINES * 8; i++) { p[i] = r.next(); if ((i - 32) % 40 >= 8) p[i] ^= (p[i] >> 3 & p[i] >> 2 & p[i] >> 1 & 0x1111111111111111ull) << 3; }      // codes below 14
        }
        f.put(panel.data(), panel.size() * 8);
    }
}
static void invent(const std::string &d) {
    Random r; File list(d + "small.txt"), small(d + "small.bin"); const auto numbers = [&](const std::string &name, int n, auto &&f) { std::vector<float> x(n); for (float &v : x) v = f(); small.put(x.data(), (size_t)n * 4); const std::string s = name + " " + std::to_string(n) + "\n"; list.put(s.data(), s.size()); };
    const auto near = [&](float a, float b) { return [&r, a, b] { return a + (b - a) * r.number(); }; }; { File f(d + "weights.bin"); std::vector<uint64_t> rates;
    for (int l = 0; l < LAYERS; l++) {
        const Layout at(l); matrix(f, r, at.panels * 128, D), matrix(f, r, D, INNER), matrix(f, r, 2 * FF, D), matrix(f, r, D, FF); const std::string b = "blk." + std::to_string(l) + "."; numbers(b + "attn_norm.weight", D, near(.5f, 1.5f)), numbers(b + "post_attention_norm.weight", D, near(.5f, 1.5f));
        if (attends(l)) { numbers(b + "attn_q_norm.weight", HD, near(.8f, 1.2f)), numbers(b + "attn_k_norm.weight", HD, near(.8f, 1.2f)); continue; }
        rates.resize((at.size - at.rate) / 8); for (uint64_t &x : rates) x = 0x3C003C003C003C00ull | (r.next() & 0x807F807F807F807Full); f.put(rates.data(), rates.size() * 8);      // BF16, about 1 / 80 with either sign
        numbers(b + "ssm_norm.weight", SIZE, near(.8f, 1.2f)), numbers(b + "ssm_a", VALUES, near(-1, -.01f)), numbers(b + "ssm_dt.bias", VALUES, near(-4, 0)), numbers(b + "ssm_conv1d.weight", 4 * MIXED, near(-.5f, .5f));
    }
    matrix(f, r, WORDS, D); } numbers("output_norm.weight", D, near(.5f, 1.5f)); for (int n : {D, INNER, FF}) numbers("signs." + std::to_string(n), n, [&] { return r.next() >> 63 ? 1.f : -1.f; });
    std::vector<uint8_t> words((size_t)32000 * (D / 128) * 28); for (size_t i = 0; i < words.size(); i += 28) { for (int j = 0; j < 26; j++) words[i + j] = r.next() >> 56; words[i + 26] = 0, words[i + 27] = 0x20; } File(d + "words.bin").put(words.data(), words.size());
}
static std::string d; static void clean() { for (const char *s : {"small.txt", "small.bin", "weights.bin", "words.bin"}) unlink((d + s).c_str()); rmdir(d.c_str()); }
int main() {
    const char *tmp = getenv("TMPDIR"); d = std::string(tmp ? tmp : "/tmp") + "/bonsai-machine-XXXXXX"; if (!mkdtemp(&d[0])) die("no temporary directory"); d += "/"; atexit(clean); invent(d); Bonsai *m = bonsai_open(d.c_str(), 4096); clean();
    unsigned s = 7; uint64_t sum = 0xCBF29CE484222325ull; std::vector<float> y(WORDS); std::vector<int> x; double spent[48];
    const auto pass = [&](int n) {                                                // the ms that this would take with all layers
        x.resize(n); for (int &w : x) s = s * 1664525 + 1013904223, w = (s >> 8) % 32000; const double t0 = now(); bonsai_step(m, x.data(), n, 1, y.data(), 0); const double all = now() - t0; bonsai_spent(m, spent, 1);
        for (float v : y) { uint32_t b; memcpy(&b, &v, 4); sum = (sum ^ b) * 0x100000001B3ull; } const double head = spent[18] + spent[19]; return 1e3 * (head + (all - head) * 64 / LAYERS);
    };
    for (int i = 0; i < 64; i++) pass(16); double best[17], read = 0; for (double &b : best) b = 1e30; for (int k = 0; k < 5; k++) for (int n = 1; n <= 16; n++) best[n] = std::min(best[n], pass(n));      // no larger ones here, because for them a processor with AMX rounds in another way
    printf("%d threads. ms for a pass of 1 to 16 tokens, the best of 5:", (int)T); for (int n = 1; n <= 16; n++) printf(" %.0f", best[n]); printf("\nchecksum %016llx after %d tokens\n", (unsigned long long)sum, bonsai_pos(m));
    for (int i = 0; i < 1024 / READ; i++) read += pass(READ); printf("Reading: %.0f tokens/s, checksum %016llx\n", 1024 / READ * READ * 1e3 / read, (unsigned long long)sum);
    // where the time of short passes goes, as the first thread sees it, and how much of it is waiting for the others
    enum { TURNS = 25, SHORT = 4 }; std::vector<double> took[SHORT + 1]; double parts[SHORT + 1][48] = {}, again[SHORT + 1] = {}; const auto twice = [&] { double a = 0; for (auto &o : m->stages.own) a += o.again; return a; };
    for (int k = 0; k < TURNS; k++) for (int n = 1; n <= SHORT; n++) { const double a = twice(); took[n].push_back(pass(n)); again[n] += (twice() - a) * 64 / LAYERS / TURNS; for (int i = 0; i < 48; i++) parts[n][i] += spent[i] * 1e3 / TURNS * (i == 18 || i == 19 ? 1 : 64. / LAYERS); }
    for (int n = 1; n <= SHORT; n++) {
        std::sort(took[n].begin(), took[n].end()); const double *p = parts[n]; printf("A pass of %d: %.0f to %.0f ms, %.0f in the middle of %d. On average the matrices took %.0f, attention %.1f, DeltaNets %.1f, the rest %.1f; %.1f of all were waiting. Lots that were done twice: %.1f\n",
            n, took[n][0], took[n].back(), took[n][TURNS / 2], (int)TURNS, p[2] + p[9] + p[12] + p[16] + p[19], p[4], p[6], p[0] + p[1] + p[8] + p[11] + p[14] + p[18], p[3], again[n]);
    }
    fflush(stdout); _exit(0);
}
