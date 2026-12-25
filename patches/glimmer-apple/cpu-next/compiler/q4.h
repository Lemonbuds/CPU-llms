// Optional b13550 Q4_K nrc=2 only. Same already-offset operand contract as backend.h.
// This is never valid for weights stored in a backend-specific repacked layout.
#pragma once
#include "backend.h"
namespace nextcpu {
namespace q4 {
struct Bias {
    int8x16_t lo,hi;
};
struct alignas(128) State {
    Bias factors[78*8];
    const void *key=nullptr;
    int k=0,p=0;
    void reset(){key=nullptr;}
    static int16x8_t sums(const block_q8_K& y){
        return vpaddq_s16(vld1q_s16(y.bsums),vld1q_s16(y.bsums+8));
    }
    void ensure(const block_q8_K *q,int n,int width){
        if(key==q && n==k && p==width)return;
        int nb=n/256;
        for(int b=0;b<nb;b++)for(int j=0;j<width/2;j++){
            auto a=sums(q[b+2*j*nb]),c=sums(q[b+(2*j+1)*nb]);
            auto low=vcombine_s8(vmovn_s16(a),vmovn_s16(c));
            auto high=vcombine_s8(vrshrn_n_s16(a,8),vrshrn_n_s16(c,8));
            factors[b*(width/2)+j]={low,high};
        }
        key=q;k=n;p=width;
    }
};
inline uint8x8_t unpack(const uint8_t *s,bool minimum) {
    uint32_t a,b;
    std::memcpy(&a,s+(minimum?4:0),4);
    std::memcpy(&b,s+8,4);
    uint32_t low=a&0x3f3f3f3fu;
    uint32_t high=(((minimum?b>>4:b)&0x0f0f0f0fu) | ((a>>2)&0x30303030u));
    return vreinterpret_u8_u64(vcreate_u64(low|(uint64_t(high)<<32)));
}
template<int C,bool RADIX>
inline void compute(const block_q4_K *w,const block_q8_K *q,int nb,int rows,Panel &panel,State& state,float *dst,size_t pitch) {
    auto d=panel.gains();
    if constexpr(RADIX)state.ensure(q,nb*256,C*2);
    for(int r=0;r<rows;r+=2) {
        float32x4_t accum[C]={};
        for(int i=0;i<nb;i++){
            auto x=w+r*nb+i,z=x+nb;
            auto mins=vreinterpretq_s8_u8(vcombine_u8(unpack(x->scales,true),unpack(z->scales,true)));
            uint8_t sa[8],sb[8];
            vst1_u8(sa,unpack(x->scales,false));vst1_u8(sb,unpack(z->scales,false));
            int32x4_t total[C]={};
            for(int g=0;g<4;g++){
                uint8x16_t bytes[4];
                #pragma clang loop unroll(full)
                for(int k=0;k<2;k++){
                    auto a=vreinterpretq_u64_u8(vld1q_u8(x->qs+32*g+16*k));
                    auto b=vreinterpretq_u64_u8(vld1q_u8(z->qs+32*g+16*k));
                    bytes[2*k]=vreinterpretq_u8_u64(vzip1q_u64(a,b));
                    bytes[2*k+1]=vreinterpretq_u8_u64(vzip2q_u64(a,b));
                }
                #pragma clang loop unroll(full)
                for(int h=0;h<2;h++){
                    int8x16_t v[4];
                    #pragma clang loop unroll(full)
                    for(int j=0;j<4;j++)v[j]=vreinterpretq_s8_u8(h?vshrq_n_u8(bytes[j],4):vandq_u8(bytes[j],vdupq_n_u8(15)));
                    auto codes=panel.scratch+(16*i+4*g+2*h)*C;
                    auto scale=vcombine_s32(vdup_n_s32(sa[2*g+h]),vdup_n_s32(sb[2*g+h]));
                    #pragma clang loop unroll(full)
                    for(int j=0;j<C;j++){
                        auto a=vmmlaq_s32(vdupq_n_s32(0),v[0],codes[j].low);
                        a=vmmlaq_s32(a,v[1],codes[j].high);
                        a=vmmlaq_s32(a,v[2],codes[C+j].low);
                        a=vmmlaq_s32(a,v[3],codes[C+j].high);
                        total[j]=vmlaq_s32(total[j],a,scale);
                    }
                }
            }
            __fp16 ax[2],az[2];
            std::memcpy(ax,x,4);std::memcpy(az,z,4);
            auto dx=vcombine_f32(vdup_n_f32(ax[0]),vdup_n_f32(az[0]));
            auto dm=vcombine_f32(vdup_n_f32(ax[1]),vdup_n_f32(az[1]));
            #pragma clang loop unroll(full)
            for(int j=0;j<C;j++){
                int32x4_t bias;
                if constexpr(RADIX){
                    auto u=state.factors[i*C+j];
                    auto hi=vmmlaq_s32(vdupq_n_s32(0),mins,u.hi);
                    bias=vmmlaq_s32(vshlq_n_s32(hi,8),mins,u.lo);
                }else{
                    auto a=State::sums(q[i+2*j*nb]),b=State::sums(q[i+(2*j+1)*nb]);
                    auto dot=[](int16x8_t s,int8x8_t m){
                        auto v=vmovl_s8(m);
                        return vaddvq_s32(vmlal_high_s16(vmull_s16(vget_low_s16(s),vget_low_s16(v)),s,v));
                    };
                    bias=int32x4_t{dot(a,vget_low_s8(mins)),dot(b,vget_low_s8(mins)),dot(a,vget_high_s8(mins)),dot(b,vget_high_s8(mins))};
                }
                auto dy=vcombine_f32(d[i*C+j],d[i*C+j]);
                accum[j]=vmlsq_f32(accum[j],vcvtq_f32_s32(bias),vmulq_f32(dm,dy));
                accum[j]=vmlaq_f32(accum[j],vcvtq_f32_s32(total[j]),vmulq_f32(dx,dy));
            }
        }
        for(int j=0;j<C;j++){
            auto a=accum[j];
            vst1_f32(dst+r+2*j*pitch,vuzp1_f32(vget_low_f32(a),vget_high_f32(a)));
            vst1_f32(dst+r+(2*j+1)*pitch,vuzp2_f32(vget_low_f32(a),vget_high_f32(a)));
        }
    }
}
inline bool run(int id,int n,int rows,int p,const void *weights,const void *q8,float *dst,size_t pitch,Panel &panel,State &state) {
    if((id!=6&&id!=7)||!weights||!dst||!legal_k(n)||!legal_p(p)||rows<=0||rows%2||rows>INT32_MAX/(n/256)||
        pitch<size_t(rows)||pitch>SIZE_MAX/(p*sizeof(float))||uintptr_t(weights)%alignof(block_q4_K)||uintptr_t(dst)%4||
        !panel.get(n,p,q8))return false;
    auto w=static_cast<const block_q4_K*>(weights);
    auto q=static_cast<const block_q8_K*>(q8);
    switch(p){
#define ITEM(P) case P: if(id==7)compute<P/2,true>(w,q,n/256,rows,panel,state,dst,pitch);else compute<P/2,false>(w,q,n/256,rows,panel,state,dst,pitch);return true
    ITEM(4);ITEM(8);ITEM(12);ITEM(16);
#undef ITEM
    }
    return false;
}
}
}
