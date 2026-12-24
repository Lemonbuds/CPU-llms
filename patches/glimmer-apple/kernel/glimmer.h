#pragma once
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
bool glimmer_tile(enum ggml_type type, int n, const void * weights, const void * inputs,
                  float * out, size_t pitch, int64_t r0, int64_t r1, int64_t c0, int64_t c1);
#ifdef __cplusplus
}
#endif
