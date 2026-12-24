/* The vocabulary heads as a library of their own, for any model. cert.py and check_head.py use it. */
#pragma GCC diagnostic ignored "-Wunused-function"   /* the ternary kernels of engine.h are for bitnet_x86.c */
#include "head.h"

pool *heads_pool(int threads) { return pool_new(threads); }
void heads_pool_free(pool *p) { pool_free(p); }
