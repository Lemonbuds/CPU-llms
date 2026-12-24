// Keep IEEE FP32 multiplication/subtraction order. Only the independent lanes change.
#include <arm_neon.h>
#include <cstring>
static inline float readhalf(const uint8_t* p){
    __fp16 x;memcpy(&x,p,2);return (float)x;
}
static inline void put4(float* out,int32x4_t v,float a,float b){
    vst1q_f32(out,vfmaq_n_f32(vdupq_n_f32(-b),vcvtq_f32_s32(v),a));
}
static inline void put16(float* o,int8x16_t v,float a,float b){
    auto x=vmovl_s8(vget_low_s8(v)),y=vmovl_high_s8(v);
    put4(o,vmovl_s16(vget_low_s16(x)),a,b);
    put4(o+4,vmovl_high_s16(x),a,b);
    put4(o+8,vmovl_s16(vget_low_s16(y)),a,b);
    put4(o+12,vmovl_high_s16(y),a,b);
}
static void unpack4(const void *vp,float *out,int64_t n){
    const uint8_t *p=(const uint8_t*)vp;
    for(;n>0;n-=256,p+=144,out+=256){
        const float d=readhalf(p),m=readhalf(p+2);
        const uint8_t *s=p+4;
        #pragma clang loop unroll(full)
        for(int k=0;k<4;k++){
            const int i=2*k;
            const float a0=d*(i<4?s[i]&63:(s[i+4]&15)|((s[i-4]>>6)<<4));
            const float b0=m*(i<4?s[i+4]&63:(s[i+4]>>4)|((s[i]>>6)<<4));
            const float a1=d*(i<4?s[i+1]&63:(s[i+5]&15)|((s[i-3]>>6)<<4));
            const float b1=m*(i<4?s[i+5]&63:(s[i+5]>>4)|((s[i+1]>>6)<<4));
            for(int j=0;j<32;j+=16){
                auto v=vld1q_u8(p+16+32*k+j);
                put16(out+64*k+j,vreinterpretq_s8_u8(vandq_u8(v,vdupq_n_u8(15))),a0,b0);
                put16(out+64*k+j+32,vreinterpretq_s8_u8(vshrq_n_u8(v,4)),a1,b1);
            }
        }
    }
}
static inline void unpack6group(float* o,uint8x16_t lo,uint8x16_t hi,float scale){
    auto u=vorrq_u8(vandq_u8(lo,vdupq_n_u8(15)),vandq_u8(hi,vdupq_n_u8(48)));
    auto v=vsubq_s8(vreinterpretq_s8_u8(u),vdupq_n_s8(32));
    // Exact product, including its sign at zero.
    int16x8_t a=vmovl_s8(vget_low_s8(v)),b=vmovl_high_s8(v);
    vst1q_f32(o,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))),scale));
    vst1q_f32(o+4,vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(a)),scale));
    vst1q_f32(o+8,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b))),scale));
    vst1q_f32(o+12,vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(b)),scale));
}
static void unpack6(const void *vp,float *out,int64_t n){
    const uint8_t *p=(const uint8_t*)vp;
    for(;n>0;n-=256,p+=210,out+=256){
        const float d=readhalf(p+208);
        for(int k=0;k<2;k++)for(int j=0;j<2;j++){
            auto lo=vld1q_u8(p+64*k+16*j),lh=vld1q_u8(p+64*k+16*j+32);
            auto hi=vld1q_u8(p+128+32*k+16*j);
            const int8_t *s=(const int8_t*)p+192+8*k+j;
            float *o=out+128*k+16*j;
            unpack6group(o,lo,vshlq_n_u8(hi,4),d*s[0]);
            unpack6group(o+32,lh,vshlq_n_u8(hi,2),d*s[2]);
            unpack6group(o+64,vshrq_n_u8(lo,4),hi,d*s[4]);
            unpack6group(o+96,vshrq_n_u8(lh,4),vshrq_n_u8(hi,2),d*s[6]);
        }
    }
}
