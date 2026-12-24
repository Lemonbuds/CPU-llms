// CPU-only projection for 4, 8 or 16 token columns. The GGUF stays packed.
// Only the Glimmer matrix dimensions and quant types in this release are eligible.
#include "glimmer.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <arm_neon.h>
#include <cstring>
#include <type_traits>

namespace {
struct Group {
    int8x16_t lo, hi;
    int scale, second;
};

// Two signs bytes carry the signs of sixteen consecutive coordinates.
inline int8x16_t sign16(int8x16_t values, const uint8_t * s) {
    const uint8x16_t bits = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    uint8x16_t signs = vcombine_u8(vdup_n_u8(s[0]), vdup_n_u8(s[1]));
    return vbslq_s8(vtstq_u8(signs, bits), vnegq_s8(values), values);
}

inline Group unpack(const block_iq3_s & b, int g) {
    const uint8_t * q = b.qs + g*8;
    const uint8_t * s = b.signs + g*4;
    const uint32_t h = b.qh[g];
    auto v = [&](int i) { return iq3s_grid[q[i] | (((h >> i) & 1) << 8)]; };
    uint32x4_t l = {v(0), v(1), v(2), v(3)}, r = {v(4), v(5), v(6), v(7)};
    int scale = (b.scales[g/2] >> (4*(g%2))) & 15;
    return {sign16(vreinterpretq_s8_u32(l),s), sign16(vreinterpretq_s8_u32(r),s+2), 1+2*scale,0};
}
inline Group unpack(const block_iq2_s & b, int g) {
    const uint8_t * q = b.qs + g*4;
    const uint32_t h = b.qh[g];
    auto v = [&](int i) { return iq2s_grid[q[i] | (((h >> (2*i)) & 3) << 8)]; };
    uint64x2_t l = {v(0),v(1)}, r = {v(2),v(3)};
    return {sign16(vreinterpretq_s8_u64(l),q+32), sign16(vreinterpretq_s8_u64(r),q+34),
            1+2*(b.scales[g]&15),1+2*(b.scales[g]>>4)};
}
inline Group signed_xxs(int8x16_t l, int8x16_t r, const uint8_t * signs) {
    uint32_t h;
    std::memcpy(&h,signs,sizeof h);
    uint64x2_t lm = {ksigns64[h&127], ksigns64[(h>>7)&127]};
    uint64x2_t rm = {ksigns64[(h>>14)&127], ksigns64[(h>>21)&127]};
    return {vbslq_s8(vreinterpretq_u8_u64(lm), vnegq_s8(l), l),
            vbslq_s8(vreinterpretq_u8_u64(rm), vnegq_s8(r), r), int(h>>28),0};
}
inline Group unpack(const block_iq3_xxs & b, int g) {
    const uint8_t * q = b.qs + g*8;
    auto v = [&](int i) { return iq3xxs_grid[q[i]]; };
    uint32x4_t l = {v(0),v(1),v(2),v(3)}, r = {v(4),v(5),v(6),v(7)};
    return signed_xxs(vreinterpretq_s8_u32(l),vreinterpretq_s8_u32(r), b.qs+64+4*g);
}
inline Group unpack(const block_iq2_xxs & b, int g) {
    const uint8_t * q = reinterpret_cast<const uint8_t *>(b.qs) + g*8;
    auto v = [&](int i) { return iq2xxs_grid[q[i]]; };
    uint64x2_t l = {v(0),v(1)}, r = {v(2),v(3)};
    return signed_xxs(vreinterpretq_s8_u64(l),vreinterpretq_s8_u64(r), q+4);
}

// One lane of the result for each token, in order.
inline int32x4_t dot4(Group w, const block_q8_K * y, int stride, int g, bool split_scale) {
    auto dot = [&](int col) {
        const int8_t * p = y[col*stride].qs + 32*g;
        int32x4_t a = vdotq_s32(vdupq_n_s32(0), w.lo, vld1q_s8(p));
        if (!split_scale) return vdotq_s32(a, w.hi, vld1q_s8(p+16));
        int32x4_t b = vdotq_s32(vdupq_n_s32(0), w.hi, vld1q_s8(p+16));
        return vmlaq_n_s32(vmulq_n_s32(a, w.scale), b, w.second);
    };
    return vpaddq_s32(vpaddq_s32(dot(0), dot(1)), vpaddq_s32(dot(2), dot(3)));
}

template<typename T, int N>
void project(const T * x, const block_q8_K * y, int blocks, float * out, size_t pitch) {
    constexpr bool xxs = std::is_same<T,block_iq3_xxs>::value || std::is_same<T,block_iq2_xxs>::value;
    constexpr bool split = std::is_same<T,block_iq2_s>::value;
    constexpr float factor = std::is_same<T,block_iq3_xxs>::value ? 0.5f :
                             std::is_same<T,block_iq2_xxs>::value ? 0.25f : split ? 0.125f : 1.0f;
    float32x4_t sum[N] = {};
    for (int i=0; i<blocks; ++i) {
        float32x4_t even[N] = {}, odd[N] = {};
        int32x4_t acc[N] = {};
        for (int g=0; g<8; ++g) {
            const Group w = unpack(x[i],g);
            for (int t=0; t<N; ++t) {
                const auto z = dot4(w, y+i+4*t*blocks, blocks, g, split);
                if (xxs) {
                    auto & dst = (g&1) ? odd[t] : even[t];
                    dst = vfmaq_n_f32(dst,vcvtq_f32_s32(z),0.5f+w.scale);
                } else if (split) acc[t] = vaddq_s32(acc[t],z);
                else acc[t] = vmlaq_n_s32(acc[t],z,w.scale);
            }
        }
        __fp16 dx;
        std::memcpy(&dx, &x[i].d, sizeof dx);
        for (int t=0; t<N; ++t) {
            const block_q8_K * a = y+i+4*t*blocks;
            const float32x4_t dy = {a[0].d,a[blocks].d,a[2*blocks].d,a[3*blocks].d};
            auto z = xxs ? vaddq_f32(even[t],odd[t]) : vcvtq_f32_s32(acc[t]);
            sum[t] = vfmaq_f32(sum[t],vmulq_n_f32(dy,float(dx)),z);
        }
    }
    for (int t=0; t<N; ++t) {
        auto z = vmulq_n_f32(sum[t],factor);
        for (int k=0; k<4; ++k) out[(4*t+k)*pitch] = z[k];
    }
}

template<typename T>
void tile(int n, const void * weights, const void * inputs, float * out, size_t pitch,
          int64_t r0, int64_t r1, int64_t c0, int64_t c1) {
    const int blocks = n/256;
    auto x = static_cast<const T *>(weights);
    auto y = static_cast<const block_q8_K *>(inputs);
    for (int64_t c=c0; c<c1; ) {
        const int width = c+16<=c1 ? 16 : c+8<=c1 ? 8 : 4;
        for (int64_t r=r0; r<r1; ++r) {
            if (width==16) project<T,4>(x+r*blocks,y+c*blocks,blocks,out+c*pitch+r,pitch);
            else if (width==8) project<T,2>(x+r*blocks,y+c*blocks,blocks,out+c*pitch+r,pitch);
            else      project<T,1>(x+r*blocks,y+c*blocks,blocks,out+c*pitch+r,pitch);
        }
        c += width;
    }
}
} // namespace

extern "C" bool glimmer_tile(enum ggml_type type, int n, const void * weights, const void * inputs,
                             float * out, size_t pitch, int64_t r0, int64_t r1, int64_t c0, int64_t c1) {
    if (n != 6656 && n != 19968 && n != 4096) return false;
    if (c1<=c0 || (c1-c0)%4) return false;
    switch (type) {
        case GGML_TYPE_IQ3_S:   tile<block_iq3_s>(n,weights,inputs,out,pitch,r0,r1,c0,c1); break;
        case GGML_TYPE_IQ2_S:   tile<block_iq2_s>(n,weights,inputs,out,pitch,r0,r1,c0,c1); break;
        case GGML_TYPE_IQ3_XXS: tile<block_iq3_xxs>(n,weights,inputs,out,pitch,r0,r1,c0,c1); break;
        case GGML_TYPE_IQ2_XXS: tile<block_iq2_xxs>(n,weights,inputs,out,pitch,r0,r1,c0,c1); break;
        default: return false;
    }
    return true;
}
