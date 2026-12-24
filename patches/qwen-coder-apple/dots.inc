// Used by a single context. Change the dispatch mask only between completed calls.
static int q_modes=0;
__attribute__((visibility("default"))) void qdecode_dot(int flags){ q_modes=flags; }
static inline int32x4_t reduce4(int32x4_t a,int32x4_t b,int32x4_t c,int32x4_t d){
    return vpaddq_s32(vpaddq_s32(a,b),vpaddq_s32(c,d));
}
static inline int32x4_t q4sum(const uint8_t* q,const int8_t* v){
    const uint8x16_t mask=vdupq_n_u8(15);
    int32x4_t r[4];
    #pragma clang loop unroll(full)
    for(int k=0;k<2;k++){
        const uint8x16_t a=vld1q_u8(q+32*k),b=vld1q_u8(q+32*k+16);
        const int8_t *u=v+64*k;
        int32x4_t lo=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(vandq_u8(a,mask)),vld1q_s8(u));
        int32x4_t hi=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(vshrq_n_u8(a,4)),vld1q_s8(u+32));
        r[2*k]=vdotq_s32(lo,vreinterpretq_s8_u8(vandq_u8(b,mask)),vld1q_s8(u+16));
        r[2*k+1]=vdotq_s32(hi,vreinterpretq_s8_u8(vshrq_n_u8(b,4)),vld1q_s8(u+48));
    }
    return reduce4(r[0],r[1],r[2],r[3]);
}
static float qdot4(int n,const block_q4_K * restrict x,const block_q8_K * restrict y){
    float sum=0;
    for(int i=0;i<n/256;i++){
        const uint8_t *s=x[i].scales;
        uint32_t a,b,c;
        memcpy(&a,s,4);memcpy(&b,s+4,4);memcpy(&c,s+8,4);
        const uint32x2_t mins={b&0x3f3f3f3fu,((c>>4)&0x0f0f0f0fu)|((b>>2)&0x30303030u)};
        const uint32x2_t scales={a&0x3f3f3f3fu,(c&0x0f0f0f0fu)|((a>>2)&0x30303030u)};
        const int16x8_t m=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
        const int16x8_t sc=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(scales)));
        const int16x8_t sy=vpaddq_s16(vld1q_s16(y[i].bsums),vld1q_s16(y[i].bsums+8));
        const int32x4_t offset=vmlal_high_s16(vmull_s16(vget_low_s16(m),vget_low_s16(sy)),m,sy);
        int32x4_t dots=vmulq_s32(q4sum(x[i].qs,y[i].qs),vmovl_s16(vget_low_s16(sc)));
        dots=vmlaq_s32(dots,q4sum(x[i].qs+64,y[i].qs+128),vmovl_high_s16(sc));
        const float d=y[i].d*GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dm=y[i].d*GGML_CPU_FP16_TO_FP32(x[i].dmin);
        sum=__builtin_fmaf(-dm,(float)vaddvq_s32(offset),sum);
        sum=__builtin_fmaf(d,(float)vaddvq_s32(dots),sum);
    }
    return sum;
}
static inline int32x4_t q6sum(uint8x16_t low,uint8x16_t high,const int8_t* y){
    uint8x16_t u=vorrq_u8(vandq_u8(low,vdupq_n_u8(15)),vandq_u8(high,vdupq_n_u8(48)));
    int8x16_t vals=vsubq_s8(vreinterpretq_s8_u8(u),vdupq_n_s8(32));
    return vdotq_s32(vdupq_n_s32(0),vals,vld1q_s8(y));
}
static float qdot6(int n,const block_q6_K * restrict x,const block_q8_K * restrict y){
    float sum=0;
    for(int i=0;i<n/256;i++){
        int32x4_t t=vdupq_n_s32(0);
        #pragma clang loop unroll(full)
        for(int j=0;j<2;j++){
            const uint8_t *lo=x[i].ql+j*64,*hi=x[i].qh+j*32;
            const int8_t *v=y[i].qs+128*j;
            int32x4_t a[4],b[4];
            #pragma clang loop unroll(full)
            for(int k=0;k<2;k++){
                uint8x16_t h=vld1q_u8(hi+16*k),l=vld1q_u8(lo+16*k),r=vld1q_u8(lo+32+16*k);
                a[k]=q6sum(l,vshlq_n_u8(h,4),v+16*k);
                a[2+k]=q6sum(r,vshlq_n_u8(h,2),v+32+16*k);
                b[k]=q6sum(vshrq_n_u8(l,4),h,v+64+16*k);
                b[2+k]=q6sum(vshrq_n_u8(r,4),vshrq_n_u8(h,2),v+96+16*k);
            }
            int16x8_t s=vmovl_s8(vld1_s8(x[i].scales+8*j));
            t=vmlaq_s32(t,reduce4(a[0],a[1],a[2],a[3]),vmovl_s16(vget_low_s16(s)));
            t=vmlaq_s32(t,reduce4(b[0],b[1],b[2],b[3]),vmovl_high_s16(s));
        }
        sum=__builtin_fmaf(y[i].d*GGML_CPU_FP16_TO_FP32(x[i].d),(float)vaddvq_s32(t),sum);
    }
    return sum;
}
