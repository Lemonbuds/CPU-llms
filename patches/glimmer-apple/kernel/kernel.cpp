// NEON projection for the Muse Glimmer 1.5 IQ tensors in llama.cpp b13550.
// Reuse the earlier 4-column dot primitive and the IQ2_XXS fallback.
#define glimmer_tile previous_glimmer_tile
#include "glimmer.cpp"
#undef glimmer_tile
#include <array>
extern "C" decltype(previous_glimmer_tile) glimmer_tile;

namespace {
struct Codes {
    // For IQ3_S, interleave the packed high bits with the eight low bytes.
    uint16_t high[256][8]{};
    uint64_t sign[256]{};
    uint64_t parity[128]{};
    uint32_t half[256]{};
    Codes() {
        for(int i=0;i<256;++i) {
            for(int k=0;k<8;++k) {
                sign[i]|=uint64_t(i&(1<<k)?255:1)<<(k*8);
                high[i][k]=((i>>k)&1)<<8;
            }
            // Every byte is even. The shift divides all four magnitudes by two.
            half[i]=iq3xxs_grid[i]>>1;
            if(i<128) parity[i]=ksigns64[i]|0x0101010101010101ULL;
        }
    }
};
alignas(64) const Codes codes;

inline Group decode(const block_iq3_s & b, int g) {
    auto idx=vaddw_u8(vld1q_u16(codes.high[b.qh[g]]),vld1_u8(b.qs+8*g));
    auto * s=b.signs+4*g;
    auto part=[&](int k) {
        uint32x4_t magnitudes={iq3s_grid[idx[k]],iq3s_grid[idx[k+1]],
                               iq3s_grid[idx[k+2]],iq3s_grid[idx[k+3]]};
        uint64x2_t signs={codes.sign[s[k/2]],codes.sign[s[k/2+1]]};
        return vmulq_s8(vreinterpretq_s8_u32(magnitudes),vreinterpretq_s8_u64(signs));
    };
    int scale=(b.scales[g/2]>>(4*(g%2)))&15;
    return {part(0),part(4),1+2*scale,0};
}

inline Group decode(const block_iq2_s & b, int g) {
    const uint8_t * q=b.qs+g*4;
    uint32_t high=b.qh[g];
    auto v=[&](int i) {return iq2s_grid[q[i]|(((high>>(2*i))&3)<<8)];};
    uint64x2_t l={v(0),v(1)},r={v(2),v(3)};
    const uint8x16_t bits={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    const uint8x16_t sl={0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
    const uint8x16_t sh={2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3};
    uint32_t raw;
    memcpy(&raw,q+32,4);
    auto signs=vreinterpretq_u8_u32(vdupq_n_u32(raw));
    auto apply=[&](int8x16_t values, uint8x16_t lanes) {
        auto mask=vtstq_u8(vqtbl1q_u8(signs,lanes),bits);
        return vbslq_s8(mask,vnegq_s8(values),values);
    };
    return {apply(vreinterpretq_s8_u64(l),sl),apply(vreinterpretq_s8_u64(r),sh),
            1+2*(b.scales[g]&15),1+2*(b.scales[g]>>4)};
}

// IQ3_XXS uses the same integer accumulator as IQ3_S here. The stock ARM
// branch maintains two partial FP32 sums of four groups. Each partial is
// integral with magnitude <= 4*32*31*128*31 < 2^24. Converting the whole
// integer sum once rounds exactly as the reference's final FP32 addition.
inline Group decode(const block_iq3_xxs & b, int g) {
    const uint8_t * q=b.qs+8*g;
    uint32_t h;
    memcpy(&h,b.qs+64+g*4,4);
    auto part=[&](int k) {
        uint32x4_t values={codes.half[q[k]],codes.half[q[k+1]],codes.half[q[k+2]],codes.half[q[k+3]]};
        uint64x2_t signs={codes.parity[(h>>(7*(k/2)))&127],codes.parity[(h>>(7*(k/2+1)))&127]};
        return vmulq_s8(vreinterpretq_s8_u32(values),vreinterpretq_s8_u64(signs));
    };
    return {part(0),part(4),1+2*int(h>>28),0};
}

template<class T>
constexpr float multiplier=std::is_same_v<T,block_iq2_s> ? .125f :
                           std::is_same_v<T,block_iq3_xxs> ? .5f : 1.f;

// Accumulate independent columns without horizontal reduction until the
// end of each superblock. A partial group uses only its valid Q8_K rows.
template<class T,int R>
inline void update(int32x4_t * acc, Group w, const block_q8_K * y, int blocks, int g) {
    #pragma clang loop unroll(full)
    for(int t=0;t<R;++t) {
        auto a=y[t*blocks].qs+32*g;
        auto lo=vdotq_s32(vdupq_n_s32(0),w.lo,vld1q_s8(a));
        if constexpr(std::is_same_v<T,block_iq2_s>) {
            auto hi=vdotq_s32(vdupq_n_s32(0),w.hi,vld1q_s8(a+16));
            acc[t]=vmlaq_n_s32(vmlaq_n_s32(acc[t],lo,w.scale),hi,w.second);
        } else {
            auto z=vdotq_s32(lo,w.hi,vld1q_s8(a+16));
            acc[t]=vmlaq_n_s32(acc[t],z,w.scale);
        }
    }
}

template<class T,int N>
void narrow(const T * x,const block_q8_K * y,int blocks,float * out,size_t pitch) {
    float sum[N]={};
    for(int i=0;i<blocks;++i) {
        int32x4_t acc[N]={};
        #pragma clang loop unroll_count(2)
        for(int g=0;g<8;++g) {
            auto w=decode(x[i],g);
            update<T,N>(acc,w,y+i,blocks,g);
        }
        __fp16 dx;
        memcpy(&dx,&x[i].d,2);
        for(int t=0;t<N;++t)
            sum[t]=__builtin_fmaf(float(dx)*y[t*blocks+i].d,float(vaddvq_s32(acc[t])),sum[t]);
    }
    for(int t=0;t<N;++t) out[t*pitch]=sum[t]*multiplier<T>;
}

template<class T,int N,int R=0>
void wide(const T * x,const block_q8_K * y,int blocks,float * out,size_t pitch) {
    constexpr bool split=std::is_same_v<T,block_iq2_s>;
    float32x4_t sum[N]={};
    std::array<float,R> extra{};
    for(int i=0;i<blocks;++i) {
        int32x4_t acc[N]={};
        std::array<int32x4_t,R> tail{};
        for(int g=0;g<8;++g) {
            auto w=decode(x[i],g);
            #pragma clang loop unroll(full)
            for(int t=0;t<N;++t) {
                auto z=dot4(w,y+i+4*t*blocks,blocks,g,split);
                if constexpr(split) acc[t]=vaddq_s32(acc[t],z);
                else acc[t]=vmlaq_n_s32(acc[t],z,w.scale);
            }
            if constexpr(R>0) update<T,R>(tail.data(),w,y+i+4*N*blocks,blocks,g);
        }
        __fp16 dx;
        memcpy(&dx,&x[i].d,2);
        for(int t=0;t<N;++t) {
            auto a=y+i+4*t*blocks;
            float32x4_t dy={a[0].d,a[blocks].d,a[2*blocks].d,a[3*blocks].d};
            sum[t]=vfmaq_f32(sum[t],vmulq_n_f32(dy,float(dx)),vcvtq_f32_s32(acc[t]));
        }
        for(int t=0;t<R;++t)
            extra[t]=__builtin_fmaf(float(dx)*y[(4*N+t)*blocks+i].d,float(vaddvq_s32(tail[t])),extra[t]);
    }
    for(int t=0;t<R;++t) out[(4*N+t)*pitch]=extra[t]*multiplier<T>;
    for(int t=0;t<N;++t) for(int k=0;k<4;++k) out[(4*t+k)*pitch]=sum[t][k]*multiplier<T>;
}

template<class T>
void run(int n,const void * weights,const void * inputs,float * dest,size_t pitch,
         int64_t r0,int64_t r1,int64_t c0,int64_t c1) {
    const int blocks=n/256;
    while(c0<c1) {
        const int len=c1-c0;
        const int width=len>=16 ? 16 : len;
        auto y=static_cast<const block_q8_K *>(inputs)+c0*blocks;
        for(int64_t r=r0;r<r1;++r) {
            auto x=static_cast<const T *>(weights)+r*blocks;
            auto out=dest+c0*pitch+r;
            switch(width) {
                case 1: narrow<T,1>(x,y,blocks,out,pitch); break;
                case 2: narrow<T,2>(x,y,blocks,out,pitch); break;
                case 3: narrow<T,3>(x,y,blocks,out,pitch); break;
                case 4: narrow<T,4>(x,y,blocks,out,pitch); break;
                case 5: narrow<T,5>(x,y,blocks,out,pitch); break;
                case 6: narrow<T,6>(x,y,blocks,out,pitch); break;
                case 7: narrow<T,7>(x,y,blocks,out,pitch); break;
                case 8: wide<T,2>(x,y,blocks,out,pitch); break;
                case 9: wide<T,2,1>(x,y,blocks,out,pitch); break;
                case 10: wide<T,2,2>(x,y,blocks,out,pitch); break;
                case 11: wide<T,2,3>(x,y,blocks,out,pitch); break;
                case 12: wide<T,3>(x,y,blocks,out,pitch); break;
                case 13: wide<T,3,1>(x,y,blocks,out,pitch); break;
                case 14: wide<T,3,2>(x,y,blocks,out,pitch); break;
                case 15: wide<T,3,3>(x,y,blocks,out,pitch); break;
                case 16: wide<T,4>(x,y,blocks,out,pitch); break;
            }
        }
        c0+=width;
    }
}
} // namespace

extern "C" bool glimmer_tile(enum ggml_type type,int n,const void * weights,const void * inputs,
                             float * out,size_t pitch,int64_t r0,int64_t r1,int64_t c0,int64_t c1) {
    if ((n!=6656 && n!=19968 && n!=4096) || c1<=c0) return false;
    switch(type) {
        case GGML_TYPE_IQ3_S:   run<block_iq3_s>(n,weights,inputs,out,pitch,r0,r1,c0,c1); break;
        case GGML_TYPE_IQ2_S:   run<block_iq2_s>(n,weights,inputs,out,pitch,r0,r1,c0,c1); break;
        case GGML_TYPE_IQ3_XXS:
            if(c1-c0==1) return false;
            run<block_iq3_xxs>(n,weights,inputs,out,pitch,r0,r1,c0,c1);
            break;
        default: return previous_glimmer_tile(type,n,weights,inputs,out,pitch,r0,r1,c0,c1);
    }
    return true;
}
