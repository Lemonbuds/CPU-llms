// The whole engine of bonsai/ without Python: a text in passes of 1 to 16 tokens and a checksum over the scores of all words after each. It has to
// be the same on every processor, whatever vectors it has. The words are made up, so nothing but the converted model is needed.
//   g++ -O3 -march=native -std=c++17 -pthread -o passes passes.cpp && ./passes MODEL_DIRECTORY [tokens before the passes] [in passes of how many, a divisor of them; 16. Longer ones are rounded in another way with AMX]
#include "../bonsai/bonsai.cpp"

int main(int count, char **args) {
    if (count < 2) die("usage: passes MODEL_DIRECTORY [tokens] [size]"); const int before = count > 2 ? atoi(args[2]) : 64, size = count > 3 ? atoi(args[3]) : 16; unsigned s = 7; const auto word = [&] { s = s * 1664525 + 1013904223; return (int)(s >> 8) % 32000; };
    Bonsai *m = bonsai_open(args[1], before + 512); std::vector<float> y(WORDS); std::vector<int> x; uint64_t sum = 0xCBF29CE484222325ull; const double t0 = now(); double last = t0;
    const auto pass = [&](int n) { x.resize(n); for (int &w : x) w = word(); bonsai_step(m, x.data(), n, 1, y.data(), 0); for (float v : y) { uint32_t b; memcpy(&b, &v, 4); sum = (sum ^ b) * 0x100000001B3ull; } };
    for (int i = 0; i < before; i += size) pass(size); printf("%d tokens in passes of %d: %.2f s\n", before, size, now() - last); last = now();
    for (int n = 1; n <= 16; n++) pass(n), printf("%d ", (int)((now() - last) * 1e3)), last = now(); printf("ms for passes of 1 to 16\nchecksum %016llx after %d tokens\n", (unsigned long long)sum, bonsai_pos(m)); fflush(stdout); _exit(0);
}
