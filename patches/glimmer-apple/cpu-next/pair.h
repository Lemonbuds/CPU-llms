// Glimmer IQ2 × Q8_K 2-row verification prototype for AArch64 with FEAT_I8MM.
// Caller owns scheduling. Supply contiguous ggml blocks and a per-worker scratch buffer.
// Returns false for layouts, edges or widths that should use glimmer_combined_tile.
#pragma once
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <arm_neon.h>
#include <cstring>
#include <type_traits>
namespace paired {
struct alignas(64) Sign {
    uint64_t pos[128];
    Sign() { for(int s=0;s<128;s++) pos[s]=ksigns64[s] | 0x0101010101010101ull; }
};
inline const Sign signs;
template<int N> struct alignas(64) Dict {
    uint64_t p[128*N];
    Dict() {
        const auto * grid = N == 512 ? iq2xs_grid : iq2xxs_grid;
        for(int j=0;j<128;j++) for(int i=0;i<N;i++) {
            int8x8_t w=vreinterpret_s8_u64(vcreate_u64(grid[i]));
            int8x8_t s=vreinterpret_s8_u64(vcreate_u64(ksigns64[j] | 0x0101010101010101ull));
            p[N*j+i]=vget_lane_u64(vreinterpret_u64_s8(vmul_s8(w,s)),0);
        }
    }
};
template<int N> inline const Dict<N> data;
struct Pair {
    int8x16_t a[4]; // two rows, eight weights in each
    int32x4_t s[2];
};
inline int32x4_t scales(int a,int b) {
    return vcombine_s32(vdup_n_s32(a*2+1),vdup_n_s32(b*2+1));
}
template<bool LUT, class T>
inline Pair decode(const T * w,int nb,int g) {
    Pair pair;
    if constexpr(std::is_same_v<T,block_iq3_xxs>) {
        // Two four-element magnitudes and one parity sign per eight coordinates.
        const auto * a=w[0].qs;
        const auto * b=w[nb].qs;
        uint32_t x,y;
        std::memcpy(&x,a+64+4*g,4); std::memcpy(&y,b+64+4*g,4);
        pair.s[0]=scales(x>>28,y>>28);
        #pragma clang loop unroll(full)
        for(int k=0;k<4;k++) {
            const int off=g*8+2*k;
            const uint32x4_t v={iq3xxs_grid[a[off]],iq3xxs_grid[a[off+1]],iq3xxs_grid[b[off]],iq3xxs_grid[b[off+1]]};
            const uint64x2_t s={signs.pos[(x>>(7*k))&127],signs.pos[(y>>(7*k))&127]};
            pair.a[k]=vmulq_s8(vreinterpretq_s8_u32(v),vreinterpretq_s8_u64(s));
        }
    } else if constexpr(std::is_same_v<T,block_iq2_xxs>) {
        const auto * a=reinterpret_cast<const unsigned char *>(w[0].qs)+8*g;
        const auto * b=reinterpret_cast<const unsigned char *>(w[nb].qs)+8*g;
        uint32_t x,y;
        std::memcpy(&x,a+4,4); std::memcpy(&y,b+4,4);
        pair.s[0]=scales(x>>28,y>>28);
        #pragma clang loop unroll(full)
        for(int k=0;k<4;k++) {
            int m=(x>>(7*k))&127, n=(y>>(7*k))&127;
            if constexpr(LUT) {
                pair.a[k]=vreinterpretq_s8_u64(uint64x2_t{data<256>.p[a[k]+256*m],data<256>.p[b[k]+256*n]});
            } else {
                uint64x2_t c={iq2xxs_grid[a[k]],iq2xxs_grid[b[k]]},s={signs.pos[m],signs.pos[n]};
                pair.a[k]=vmulq_s8(vreinterpretq_s8_u64(c),vreinterpretq_s8_u64(s));
            }
        }
    } else {
        int x=w[0].scales[g], y=w[nb].scales[g];
        pair.s[0]=scales(x&15,y&15);
        pair.s[1]=scales(x>>4,y>>4);
        #pragma clang loop unroll(full)
        for(int k=0;k<4;k++) {
            int a=w[0].qs[g*4+k], b=w[nb].qs[g*4+k];
            if constexpr(LUT) {
                pair.a[k]=vreinterpretq_s8_u64(uint64x2_t{data<512>.p[a],data<512>.p[b]});
            } else {
                uint64x2_t c={iq2xs_grid[a&511],iq2xs_grid[b&511]},s={signs.pos[a>>9],signs.pos[b>>9]};
                pair.a[k]=vmulq_s8(vreinterpretq_s8_u64(c),vreinterpretq_s8_u64(s));
            }
        }
    }
    return pair;
}
// Column-pair reordering is shared by the entire row strip, including both scales.
struct alignas(16) Two { int8x16_t low,high; };
template<int C>
inline void pack(const block_q8_K * y,int nb,Two * temp) {
    for(int t=0;t<C;t++) {
        auto * a=y+2*t*nb,*b=a+nb;
        for(int i=0;i<nb;i++) for(int j=0;j<16;j++) {
            auto x=vreinterpretq_s64_s8(vld1q_s8(a[i].qs+16*j));
            auto z=vreinterpretq_s64_s8(vld1q_s8(b[i].qs+16*j));
            temp[(i*16+j)*C+t]={vreinterpretq_s8_s64(vzip1q_s64(x,z)),vreinterpretq_s8_s64(vzip2q_s64(x,z))};
        }
    }
}
template<int C,bool LUT,class T>
inline void process(const T * weights,const block_q8_K * y,int nb,Two * temp,
                    float * out,int rows,size_t pitch) {
    constexpr bool split=std::is_same_v<T,block_iq2_xs>;
    pack<C>(y,nb,temp);
    for(int r=0;r<rows;r+=2) {
        float32x4_t sums[C]={};
        for(int i=0;i<nb;i++) {
            int32x4_t z[C]={};
            auto w=weights+r*nb+i;
            for(int g=0;g<8;g++) {
                auto p=decode<LUT>(w,nb,g);
                const Two * act=temp+(16*i+g*2)*C;
                #pragma clang loop unroll(full)
                for(int t=0;t<C;t++) {
                    auto a=vmmlaq_s32(vdupq_n_s32(0),p.a[0],act[t].low);
                    a=vmmlaq_s32(a,p.a[1],act[t].high);
                    auto b=vmmlaq_s32(split?vdupq_n_s32(0):a,p.a[2],act[t+C].low);
                    b=vmmlaq_s32(b,p.a[3],act[t+C].high);
                    if constexpr(split) z[t]=vmlaq_s32(vmlaq_s32(z[t],a,p.s[0]),b,p.s[1]);
                    else z[t]=vmlaq_s32(z[t],b,p.s[0]);
                }
            }
            __fp16 a,b;
            std::memcpy(&a,&w[0].d,2); std::memcpy(&b,&w[nb].d,2);
            auto dw=vcombine_f32(vdup_n_f32(float(a)),vdup_n_f32(float(b)));
            #pragma clang loop unroll(full)
            for(int t=0;t<C;t++) {
                float32x2_t dy={y[2*t*nb+i].d,y[(2*t+1)*nb+i].d};
                auto dot=vcvtq_f32_s32(z[t]);
                if constexpr(!split) dot=vmulq_n_f32(dot,0.5f);
                sums[t]=vfmaq_f32(sums[t],vmulq_f32(dw,vcombine_f32(dy,dy)),dot);
            }
        }
        for(int t=0;t<C;t++) {
            auto q=vmulq_n_f32(sums[t],split ? .125f : (std::is_same_v<T,block_iq3_xxs> ? .5f : .25f));
            vst1_f32(out+r+2*t*pitch,vuzp1_f32(vget_low_f32(q),vget_high_f32(q)));
            vst1_f32(out+r+(2*t+1)*pitch,vuzp2_f32(vget_low_f32(q),vget_high_f32(q)));
        }
    }
}
template<bool LUT,class T>
bool route(const T * weights,const block_q8_K * y,int n,Two * temp,float * out,int rows,size_t pitch,int len) {
    switch(len) {
#define WIDTH(C) case 2*C: process<C,LUT>(weights,y,n/256,temp,out,rows,pitch); return true
        WIDTH(1); WIDTH(2); WIDTH(4); WIDTH(6); WIDTH(8);
#undef WIDTH
        default: return false;
    }
}
template<bool LUT>
bool run(ggml_type kind,int n,const void * weights,const block_q8_K * y,
         Two * temp,size_t scratch_bytes,float * out,int rows,size_t pitch,int len) {
    if ((n!=6656 && n!=19968 && n!=4096) || rows<=0 || rows%2 ||
        size_t(rows)>pitch || len<=0 || scratch_bytes<size_t(n)*len) return false;
    if(kind==GGML_TYPE_IQ2_XXS)
        return route<LUT>((const block_iq2_xxs*)weights,y,n,temp,out,rows,pitch,len);
    if(kind==GGML_TYPE_IQ2_XS)
        return route<LUT>((const block_iq2_xs*)weights,y,n,temp,out,rows,pitch,len);
    return false;
}
}
