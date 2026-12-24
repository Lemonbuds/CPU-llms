# Faster 4 and 6-bit kernels for llama.cpp on Apple processors

For llama.cpp b13550 and Qwen2.5-Coder 3B Instruct (Q4_K_M), on the CPU alone. 1.12 times from question to last word on an M3 over twelve requests (two rounds: 0.98 and 1.27), 20.6 against 18.7 tokens/s on an M1 Max. The words and the bits of
all scores were the same.

```sh
bash setup.sh        # on a Mac: fetches llama.cpp and the model, builds into a new temporary directory, tests the kernels
```

[METHOD.md](METHOD.md) explains the kernels. `results/` has the numbers of each pair. The model's licence (Qwen Research) does not allow commercial use; the patches are Apache 2.0 and the parts from llama.cpp MIT.
