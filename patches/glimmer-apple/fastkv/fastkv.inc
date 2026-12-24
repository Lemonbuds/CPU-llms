// Apple ARM64, b13550. All candidate rows use the indexed single-row arithmetic.
// Enable only between synchronized graphs. Native prefill is unchanged.
#include <atomic>
#if !defined(__ARM_NEON) || !defined(__ARM_FEATURE_FMA) || defined(__ARM_FEATURE_SVE) || defined(__FAST_MATH__)
#error This overlay requires the b13550 NEON f16_f32 dot product
#endif
namespace fastkv {
constexpr int D = 128, H = 32, KV = 2, B = 32, Q = 16;
static_assert(GGML_F32_STEP == 16 && GGML_F32_EPR == 4 && GGML_F32_ARR == 4);
static std::atomic<int> enabled{0};
static std::atomic<uint64_t> calls{0};

// A transposed cache still has contiguous channels. Widen once per group.
static inline void load(const char * p, float * dst) {
    const __fp16 * src = (const __fp16 *) p;
    for (int d=0; d<D; d+=8) {
        float16x8_t x = vld1q_f16(src+d);
        vst1q_f32(dst+d, vcvt_f32_f16(vget_low_f16(x)));
        vst1q_f32(dst+d+4, vcvt_f32_f16(vget_high_f16(x)));
    }
}

// Mirror ggml_vec_dot_f16_f32: two separate 64-wide FP32 SIMD reductions,
// combined in double and rounded once to float.
static inline float dot(const float * x, const float * y) {
    double s = 0;
    #pragma clang loop unroll(full)
    for (int t=0; t<128; t+=64) {
        float32x4_t sum[4] = {};
        #pragma clang loop unroll(full)
        for (int d=t; d<t+64; d+=16) {
            #pragma clang loop unroll(full)
            for (int i=0; i<4; ++i) {
                sum[i] = vfmaq_f32(sum[i], vld1q_f32(x+d+4*i), vld1q_f32(y+d+4*i));
            }
        }
        auto p = vaddq_f32(sum[0], sum[2]);
        auto r = vaddq_f32(sum[1], sum[3]);
        s += double(vaddvq_f32(vaddq_f32(p,r)));
    }
    return float(s);
}

struct State {
    const float * query;
    const ggml_fp16_t * mask;
    float * out;
    float maximum;
    float total;
};

static inline void step(State & state, int count, const float * keys, const float * values,
                        const int32_t * index, int column, float scale) {
    float M = state.maximum, S = state.total;
    const auto * mask = state.mask + column;
    float * out = state.out;
    for (int j=0; j<count; ++j) {
        const float mv = GGML_CPU_FP16_TO_FP32(mask[j]);
        if (mv == -INFINITY || index[j]<0) continue;
        float s = dot(keys+j*D,state.query);
        s = s*scale;
        s += mv;
        float ms = 1.f, vs = 1.f;
        if (s > M) {
            ms = expf(M-s);
            M = s;
            ggml_vec_scale_f32(D, out, ms);
        } else {
            vs = expf(s-M);
        }
        const float * v = values+j*D;
        for (int d=0; d<D; d+=4) {
            vst1q_f32(out+d,vfmaq_n_f32(vld1q_f32(out+d), vld1q_f32(v+d), vs));
        }
        S = S*ms + vs;
    }
    state.maximum = M;
    state.total = S;
}

// Four heads share one query position and one cache head. Each vector lane
// of the returned score corresponds to a different head.
static inline float32x4_t dot4(const float * x, const State * s) {
    float64x2_t lo = vdupq_n_f64(0.), hi = vdupq_n_f64(0.);
    #pragma clang loop unroll(full)
    for (int t=0; t<D; t+=64) {
        float32x4_t sum[4][4] = {};
        #pragma clang loop unroll(full)
        for (int d=t; d<t+64; d+=16) {
            #pragma clang loop unroll(full)
            for (int j=0; j<4; ++j) {
                const auto key = vld1q_f32(x+d+4*j);
                #pragma clang loop unroll(full)
                for (int h=0; h<4; ++h) {
                    const auto q = vld1q_f32(s[h].query+d+4*j);
                    sum[h][j] = vfmaq_f32(sum[h][j], key, q);
                }
            }
        }
        float32x4_t r[4];
        #pragma clang loop unroll(full)
        for (int h=0; h<4; ++h) {
            const auto a = vaddq_f32(sum[h][0],sum[h][2]);
            const auto b = vaddq_f32(sum[h][1],sum[h][3]);
            r[h] = vaddq_f32(a,b);
        }
        const auto v0 = vpaddq_f32(r[0],r[1]);
        const auto v1 = vpaddq_f32(r[2],r[3]);
        const auto r64=vpaddq_f32(v0,v1);
        lo=vaddq_f64(lo,vcvt_f64_f32(vget_low_f32(r64)));
        hi=vaddq_f64(hi,vcvt_f64_f32(vget_high_f32(r64)));
    }
    return vcombine_f32(vcvt_f32_f64(lo),vcvt_f32_f64(hi));
}

// If a block has no new maximum all online softmax updates use ms=1.
// Prepare the scalar exponentials in the original order. Applying V four
// heads at once and keeping 16 channels per head in registers saves traffic.
static bool quad(State * s, const float * keys, const float * values, int column, float scale) {
    const auto * mask=s->mask+column;
    for (int c=0;c<B;++c) if (mask[c]!=0) return false;
    const float32x4_t max = {s[0].maximum,s[1].maximum,s[2].maximum,s[3].maximum};
    float32x4_t w[B];
    uint32x4_t changed = vdupq_n_u32(0);
    for (int c=0;c<B;++c) {
        const auto score = vmulq_n_f32(dot4(keys+c*D,s),scale);
        changed = vorrq_u32(changed,vcgtq_f32(score,max));
        w[c] = vsubq_f32(score,max);
    }
    if (vmaxvq_u32(changed)) return false;
    float32x4_t sums = {s[0].total,s[1].total,s[2].total,s[3].total};
    for (int c=0;c<B;++c) {
        const auto v=w[c];
        w[c]=float32x4_t{expf(v[0]),expf(v[1]),expf(v[2]),expf(v[3])};
        sums=vaddq_f32(sums,w[c]);
    }
    for (int h=0;h<4;++h) s[h].total=sums[h];
    for (int d=0;d<D;d+=16) {
        float32x4_t y[4][4];
        #pragma clang loop unroll(full)
        for (int h=0;h<4;++h)
            for (int j=0;j<4;++j) y[h][j]=vld1q_f32(s[h].out+d+4*j);
        #pragma clang loop unroll(disable)
        for (int c=0;c<B;++c) {
            #pragma clang loop unroll(full)
            for (int j=0;j<4;++j) {
                const auto v=vld1q_f32(values+c*D+d+4*j);
                y[0][j]=vfmaq_laneq_f32(y[0][j],v,w[c],0);
                y[1][j]=vfmaq_laneq_f32(y[1][j],v,w[c],1);
                y[2][j]=vfmaq_laneq_f32(y[2][j],v,w[c],2);
                y[3][j]=vfmaq_laneq_f32(y[3][j],v,w[c],3);
            }
        }
        #pragma clang loop unroll(full)
        for (int h=0;h<4;++h)
            for (int j=0;j<4;++j) vst1q_f32(s[h].out+d+4*j,y[h][j]);
    }
    return true;
}

static bool dispatch(const ggml_compute_params * params, ggml_tensor * dst) {
    if (!enabled.load(std::memory_order_relaxed) || params->use_ref) return false;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const auto * mask = dst->src[3], * rows = dst->src[5];
    if (q->ne[0]!=D || k->ne[0]!=D || v->ne[0]!=D || q->ne[1]<1 || q->ne[1]>16 ||
        q->ne[2]!=H || k->ne[2]!=KV || v->ne[2]!=KV ||
        q->ne[3]!=1 || k->ne[3]!=1 || v->ne[3]!=1 || k->ne[1]!=v->ne[1] ||
        q->type!=GGML_TYPE_F32 || k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 ||
        !mask || mask->type!=GGML_TYPE_F16 || mask->ne[2]!=1 || mask->ne[3]!=1 ||
        mask->ne[1]<q->ne[1] || mask->nb[0]!=sizeof(ggml_fp16_t) ||
        !rows || rows->type!=GGML_TYPE_I32 || rows->nb[0]!=sizeof(int32_t) ||
        rows->ne[0]<1024 || rows->ne[0]>1048576 || rows->ne[0]>mask->ne[0] ||
        dst->src[4] || dst->src[6] || dst->src[7] ||
        dst->type!=GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        ggml_get_type_traits_cpu(k->type)->vec_dot_type!=GGML_TYPE_F32) return false;
    float op[3];
    memcpy(op,dst->op_params,sizeof(op));
    if (op[1]!=0.f || op[2]!=0.f) return false;
    if (!params->ith) calls.fetch_add(1, std::memory_order_relaxed);
    const int n = int(q->ne[1]);
    const int cols = int(rows->ne[0]);
    const auto * ids = (const int32_t *) rows->data;
    // Consecutive query rows share one KV head. Partitioning query rows
    // between workers avoids a cross-thread softmax merge.
    const int per = n*H/KV;
    const int block = std::min(Q, std::max(1, per*KV / params->nth));
    const int blocks = (per+block-1) / block;
    alignas(64) float keys[B*D], values[B*D];
    State states[Q];
    for (int task=params->ith; task<blocks*KV; task+=params->nth) {
        const int kv = task / blocks;
        const int first = (task % blocks) * block;
        const int nr = std::min(block,per-first);
        for (int row=0; row<nr; ++row) {
            const int h = kv*(H/KV) + (first+row)%(H/KV);
            const int p = (first+row)/(H/KV);
            auto * out = (float *) dst->data + (p*H+h)*D;
            memset(out,0,D*sizeof(float));
            states[row] = {(const float *) ((const char *) q->data + p*q->nb[1] + h*q->nb[2]),
                           (const ggml_fp16_t *) ((const char *) mask->data + p*mask->nb[1]),
                           out,-INFINITY,0.f};
        }
        for (int ic=0; ic<cols; ic+=B) {
            const int width = std::min(B,cols-ic);
            bool all_rows = width==B;
            for (int j=0; j<width; ++j) {
                const int id = ids[ic+j];
                if (id<0) { all_rows=false; continue; }
                if (id>=k->ne[1]) {
                    for (int r=0;r<nr;++r)
                        GGML_ASSERT(GGML_CPU_FP16_TO_FP32(states[r].mask[ic+j]) == -INFINITY);
                    all_rows=false;
                    continue;
                }
                load((const char *) k->data + id*k->nb[1] + kv*k->nb[2], keys+j*D);
                load((const char *) v->data + id*v->nb[1] + kv*v->nb[2], values+j*D);
            }
            for (int row=0; row<nr;) {
                if (all_rows && row+4<=nr && states[row].mask==states[row+3].mask &&
                    quad(states+row,keys,values,ic,op[0])) {
                    row+=4;
                } else {
                    step(states[row],width,keys,values,ids+ic,ic,op[0]);
                    ++row;
                }
            }
        }
        for (int row=0; row<nr; ++row) {
            const float S = states[row].total;
            ggml_vec_scale_f32(D,states[row].out, S==0.f ? 0.f : 1.f/S);
        }
    }
    return true;
}
}
extern "C" void glimmer_fastkv_mode(int);
extern "C" uint64_t glimmer_fastkv_calls();
extern "C" __attribute__((visibility("default"))) void glimmer_fastkv_mode(int value) {
    GGML_ASSERT(value==0 || value==1);
    fastkv::enabled.store(value,std::memory_order_relaxed);
}
extern "C" __attribute__((visibility("default"))) uint64_t glimmer_fastkv_calls() {
    return fastkv::calls.load(std::memory_order_relaxed);
}
