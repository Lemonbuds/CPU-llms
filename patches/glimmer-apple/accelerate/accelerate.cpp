// CPU-only Glimmer prefill. Reuse the existing signed-byte decoder and
// NEON fallback. Call SGEMM on integral operands for one superblock at a time.
#include <Accelerate/Accelerate.h>
#include "../kernel/kernel.cpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <vector>

extern "C" {
void glimmer_sgemm_mode(int mode);
uint64_t glimmer_sgemm_calls();
uint64_t glimmer_sgemm_fallbacks();
bool glimmer_sgemm(enum ggml_type type, int n, int rows, int positions, const void * weights,
                   const void * inputs, float * output, int ith, int nth);
}

namespace {
std::atomic<int> enabled{0};
std::atomic<uint64_t> calls{0}, fallbacks{0};
constexpr int strip=128;

inline void write_int16(float * out, int16x8_t x) {
    vst1q_f32(out,   vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))));
    vst1q_f32(out+4, vcvtq_f32_s32(vmovl_high_s16(x)));
}
inline void write_q8(float * out, int8x16_t values) {
    write_int16(out,vmovl_s8(vget_low_s8(values)));
    write_int16(out+8,vmovl_high_s8(values));
}
inline void write_iq(float * out, int8x16_t values, int scale) {
    auto scales = vdup_n_s8(int8_t(scale));
    write_int16(out,vmull_s8(vget_low_s8(values),scales));
    write_int16(out+8,vmull_s8(vget_high_s8(values),scales));
}
inline Group decode(const block_iq2_xxs & b, int g) {
    auto w=unpack(b,g);
    w.scale=1+2*w.scale;
    return w;
}

template<class T>
void panel(ggml_type type, const T * x, const block_q8_K * y, int blocks, int rows, int positions,
           float * out, int ith, int nth) {
    constexpr bool split=std::is_same_v<T,block_iq2_s>;
    constexpr bool xxs=std::is_same_v<T,block_iq2_xxs>;
    constexpr float factor=xxs ? .25f : multiplier<T>;
    // Per-worker scratch is bounded by 1664 KiB at 1,024 positions.
    static thread_local std::vector<float> scratch;
    const size_t need=(positions+strip)*256 + positions*strip;
    if(scratch.size()<need) scratch.resize(need);
    float * a=scratch.data();
    float * b=a+positions*256;
    float * c=b+strip*256;
    for(int begin=ith*strip;begin<rows;begin+=nth*strip) {
        int m=std::min(rows-begin,strip);
        alignas(64) float dx[strip];
        bool unsafe[strip]={};
        for(int i=0;i<blocks;++i) {
            for(int t=0;t<positions;++t) {
                const auto * v=y[t*blocks+i].qs;
                for(int j=0;j<256;j+=16) write_q8(a+t*256+j,vld1q_s8(v+j));
            }
            for(int r=0;r<m;++r) {
                const T & w=x[(begin+r)*blocks+i];
                __fp16 d; memcpy(&d,&w.d,2); dx[r]=d;
                uint32_t norm=0;
                for(int g=0;g<8;++g) {
                    const auto z=decode(w,g);
                    int hi=split ? z.second : z.scale;
                    write_iq(b+r*256+32*g,z.lo,z.scale);
                    write_iq(b+r*256+32*g+16,z.hi,hi);
                    if constexpr(!std::is_same_v<T,block_iq3_s>) {
                        norm+=vaddlvq_s8(vabsq_s8(z.lo))*z.scale;
                        norm+=vaddlvq_s8(vabsq_s8(z.hi))*hi;
                    }
                }
                // A Q8 code has magnitude <= 128. This bounds every partial
                // dot by 2^24, independent of the SGEMM reduction order.
                unsafe[r]|=norm > (1u<<17);
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,positions,m,256,
                        1.f,a,256,b,256,0.f,c,m);
            for(int t=0;t<positions;++t) {
                float * dest=out+t*rows+begin;
                const float * z=c+t*m;
                float dy=y[t*blocks+i].d;
                for(int r=0;r<m;r+=4) {
                    auto sum=i ? vld1q_f32(dest+r) : vdupq_n_f32(0.f);
                    auto dot=vld1q_f32(z+r);
                    if constexpr(xxs) dot=vmulq_n_f32(dot,.5f);
                    sum=vfmaq_f32(sum,vmulq_n_f32(vld1q_f32(dx+r),dy),dot);
                    if(i+1==blocks) sum=vmulq_n_f32(sum,factor);
                    vst1q_f32(dest+r,sum);
                }
            }
        }
        for(int r=0;r<m;++r) if(unsafe[r]) {
            fallbacks.fetch_add(1,std::memory_order_relaxed);
            if(!glimmer_tile(type,blocks*256,x,y,out,rows,begin+r,begin+r+1,0,positions))
                std::abort();
        }
    }
}
} // namespace

extern "C" void glimmer_sgemm_mode(int mode) { enabled.store(mode==1); }
extern "C" uint64_t glimmer_sgemm_calls() { return calls.load(); }
extern "C" uint64_t glimmer_sgemm_fallbacks() { return fallbacks.load(); }
extern "C" bool glimmer_sgemm(enum ggml_type type, int n, int rows, int positions, const void * weights,
                              const void * inputs, float * output, int ith, int nth) {
    if(!enabled.load(std::memory_order_relaxed) || positions<256 || positions>1024 ||
       (positions&3) || (rows&3) || (n!=6656 && n!=19968 && n!=4096)) return false;
    auto y=static_cast<const block_q8_K *>(inputs);
    #define RUN(T) panel(type,static_cast<const T *>(weights),y,n/256,rows,positions,output,ith,nth)
    switch(type) {
        case GGML_TYPE_IQ3_S: RUN(block_iq3_s); break;
        case GGML_TYPE_IQ2_S: RUN(block_iq2_s); break;
        case GGML_TYPE_IQ3_XXS: RUN(block_iq3_xxs); break;
        case GGML_TYPE_IQ2_XXS: RUN(block_iq2_xxs); break;
        default: return false;
    }
    #undef RUN
    if(!ith) calls.fetch_add(1,std::memory_order_relaxed);
    return true;
}
