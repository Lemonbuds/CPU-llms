#include "unpack.inc"
// A worker owns exclusive output columns and one reusable strip of weights.
// Only the output-axis partition changes. The reduction dimension is complete.
#include <dispatch/dispatch.h>
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <memory>
static int q_rows=0, q_workers=0;
static uint64_t q_ops=0,q_full=0,q_peak=0,q_bytes=0;
extern "C" __attribute__((visibility("default"))) void qdecode_config(int rows,int workers,uint64_t *counts){
    if(counts){
        counts[0]=q_ops; counts[1]=q_full; counts[2]=q_peak; counts[3]=q_bytes;
    }else{
        q_rows=rows;q_workers=workers;q_ops=q_full=q_peak=q_bytes=0;
    }
}
struct Strip {
    const char *src;
    const float *a;
    float *dst,*scratch;
    ggml_to_float_t expand;
    int64_t stride, width, cols, positions, height, workers;
    static void apply(void *args,size_t w){
        auto &s=*static_cast<Strip*>(args);
        float *buf=s.scratch+w*s.width*s.height;
        for(int64_t begin=w*s.height;begin<s.cols;begin+=s.height*s.workers){
            const int64_t rows=std::min(s.height,s.cols-begin);
            for(int64_t j=0;j<rows;++j)s.expand(s.src+(j+begin)*s.stride,buf+j*s.width,s.width);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,
                        s.positions,rows,s.width,1.f,s.a,s.width,buf,s.width,0.f,s.dst+begin,s.cols);
        }
    }
};
