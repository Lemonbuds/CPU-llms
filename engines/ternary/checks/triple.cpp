// The format TRIPLE of the big matrices: what bonsai/convert.cpp packs, times what ../inkling/triple.h multiplies, against the plain product in double precision.
//   g++ -O3 -march=native -std=c++17 -pthread -DMODEL_LAYOUT='"../bonsai/layout.h"' -o triple triple.cpp && ./triple
// The checksum has to be 4021ce1397ea3b2f on every machine, with every kind of vectors.
#include "../inkling/triple.h"
#include "../bonsai/convert.cpp"

int main() {
    tiles_on(); unsigned s = 7; const auto next = [&] { s = s * 1664525 + 1013904223; return s >> 8; }; const auto normal = [&] { const double u = (next() % 100000 + 1) / 100001., v = next() % 100000 / 100000.; return sqrt(-2 * log(u)) * cos(6.2831853 * v); };
    uint64_t sum = 0xCBF29CE484222325ull;
    for (int in : {5120, 6144, 17408}) {
        enum { ROWS = 512, MANY = 40 }; const int G = in / 128; std::vector<uint8_t> file((size_t)ROWS * G * 28); static const int power[5] = {1, 3, 9, 27, 81};
        for (size_t b = 0; b < file.size(); b += 28) { for (int i = 0; i < 26; i++) { int c = 0; for (int d = 0; d < 5; d++) c += power[d] * (int)(next() % 3); file[b + i] = (c * 256 + 242) / 243; } const uint16_t h = _cvtss_sh(.01f + next() % 1000 * 2e-5f, 0); memcpy(&file[b + 26], &h, 2); }
        uint8_t *w = (uint8_t *)big(matrix_of(TRIPLE, ROWS, in)); pack_triple(file.data(), 256, in, 0, w); pack_triple(file.data() + (size_t)256 * G * 28, 256, in, 256, w);       // in two parts, as the converter does it
        arrange(w, ROWS, in);
        std::vector<float> x((size_t)MANY * in); std::vector<double> right((size_t)MANY * ROWS); for (float &v : x) v = normal() * (1 + (&v - x.data()) / 128 % 3);
        Arena A; float *y = A.take<float>((size_t)MANY * ROWS), *z = A.take<float>((size_t)MANY * ROWS);      // the engines' outputs begin at a cache line, and long passes count on it
        for (int r = 0; r < ROWS; r++) { std::vector<double> row(in); for (int g = 0; g < G; g++) { int v[128]; float f; three(&file[((size_t)r * G + g) * 28], v, &f); for (int i = 0; i < 128; i++) row[128 * g + i] = (double)f * v[i]; } for (int i = 0; i < MANY; i++) { double a = 0; for (int j = 0; j < in; j++) a += row[j] * x[(size_t)i * in + j]; right[(size_t)i * ROWS + r] = a; } }
        Inputs m; m.make(A, in, MANY + 32, 16); const auto error = [&](int n) { double e = 0, all = 0; for (int i = 0; i < n * ROWS; i++) e += pow(y[i] - right[i], 2), all += right[i] * right[i]; return sqrt(e / all); }; const auto aligned = [&](int i) { alignas(64) static float u[17408]; memcpy(u, &x[(size_t)i * in], in * 4); return u; };
        for (int i = 0; i < 16; i++) m.put(i, aligned(i)); m.times(w, 0, ROWS / 128, 16, y, ROWS); printf("%5d inputs: relative error of passes of a few positions %.4f", in, error(16)); bool same = true;
        for (bool tiles : {false, true}) { m.few.tiles = tiles; for (int i = 0; i < 16; i++) m.put(i, aligned(i)); for (int n = 1; n <= 16; n++) { m.times(w, 0, ROWS / 128, n, z, ROWS); for (int i = 0; i < n * ROWS; i++) same &= z[i] == y[i]; } } printf(", %s for 1 to 16 positions with tables and with tiles", same ? "the same numbers" : "DIFFERENT NUMBERS"); for (int i = 0; i < 16 * ROWS; i++) { uint32_t b; memcpy(&b, &y[i], 4); sum = (sum ^ b) * 0x100000001B3ull; }
        m.wide = true; for (int i = 0; i < MANY; i++) m.put(i, aligned(i)); m.times(w, 0, ROWS / 128, MANY, y, ROWS); printf("; of %d positions %.4f\n", MANY, error(MANY));
    }
    printf("checksum %016llx\n", (unsigned long long)sum);
}
