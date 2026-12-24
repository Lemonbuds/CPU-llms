// Synthetic attention only. Alternate reference and override using the
// same graph, data, pool and binary. Tests use no model data or prompts.
#include "ggml-cpu.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
using Switch = void(*)(int);
using Counter = uint64_t(*)();
constexpr int D=128,H=32,KV=2;
static Switch toggle;
static Counter calls;
static int dump=-1;
static ggml_threadpool * pool;

static void trial(int columns, int n, int pattern, int pairs, unsigned seed) {
    const int m = columns;
    const int req = m*(KV*D*4+4+n*2)+(16<<20);
    auto * ctx = ggml_init({size_t(req),nullptr,false});
    assert(ctx);
    auto matrix=[&](ggml_type t, int positions, int heads) {
        auto * data=ggml_new_tensor_3d(ctx,t,D,heads,positions);
        if (pattern==3) return ggml_view_3d(ctx,data,D,positions,heads,
            D*ggml_type_size(t),positions*D*ggml_type_size(t),0);
        return ggml_permute(ctx,data,0,2,1,3);
    };
    auto * q=matrix(GGML_TYPE_F32,n,H);
    auto * k=matrix(GGML_TYPE_F16,m,KV);
    auto * v=matrix(GGML_TYPE_F16,m,KV);
    auto * mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,m,n);
    auto * ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,m,1);
    auto * rows=(int32_t *) ids->data;
    auto * bias=(ggml_fp16_t *)mask->data;
    std::mt19937 rng(seed);
    auto value=[&](){return int32_t(rng())*0x1p-31f;};
    auto half=[](float x) { return ggml_fp32_to_fp16(x); };
    for (int i=0; i<H*D*n; ++i) ((float *)q->data)[i]=value()*(pattern==2?18.f:3.f);
    for (int i=0; i<m*KV*D; ++i) {
        ((ggml_fp16_t *)k->data)[i]=half(value()*2.f);
        ((ggml_fp16_t *)v->data)[i]=half(value()*2.f);
    }
    for (int c=0;c<m;++c) rows[c]=c;
    if (pattern==1) std::shuffle(rows,rows+m,rng);
    if (pattern==3) std::reverse(rows,rows+m);
    for (int c=0;c<m;++c) {
        if ((pattern==1 && c%7==0) || (pattern==3 && c%9==0)) rows[c]=-1;
        for (int p=0;p<n;++p) {
            bool off=c>=m-n+p+1 || (pattern==1 && (p==n-1 || rng()%7==0));
            float mv=pattern==1 || pattern==2 ? value()*3.f : 0.f;
            bias[p*m+c]=half(off?-INFINITY:mv);
        }
    }
    if (pattern==6) {
        // Uniform scores. In the first three channels the only nonzero
        // values occur at the beginning, halfway point and last row.
        assert(n==1);
        memset(q->data,0,ggml_nbytes(q));
        memset(v->data,0,ggml_nbytes(v));
        for (int h=0;h<KV;++h) for (int c=0;c<m;++c) {
            auto * z=(ggml_fp16_t *)v->data+(c*KV+h)*D;
            if (c==0) z[0]=half(1.f);
            if (c==m/2) z[1]=half(2.f);
            if (c==m-1) z[2]=half(4.f);
            z[3]=half(1.f);
        }
    }
    const float scale=1.f/sqrtf(float(D));
    auto * res=pattern==5 ? ggml_flash_attn_ext(ctx,q,k,v,mask,scale,0,0)
          : ggml_flash_attn_ext_rows(ctx,q,k,v,mask,ids,scale,0,pattern==4?5.f:0.f);
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,res);
    auto plan=ggml_graph_plan(graph,4,pool);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data=scratch.data();
    if (dump>=0) {
        if (dump) toggle(1);
        assert(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
        assert(std::fwrite(res->data,1,ggml_nbytes(res),stdout)==ggml_nbytes(res));
        if (dump) toggle(0);
        ggml_free(ctx);
        return;
    }
    std::vector<float> ref(n*H*D);
    bool have=false;
    for (int t=-1;t<pairs;++t) {
        double us[2]={};
        size_t wrong=0;
        uint64_t start=calls();
        const int first=t<0 ? 0 : ((t+1)%2);
        for (int i=0;i<2;++i) {
            int mode=i^first;
            toggle(mode);
            std::memset(res->data,0xff,ggml_nbytes(res));
            auto begin=Clock::now();
            const auto status=ggml_graph_compute(graph,&plan);
            auto end=Clock::now();
            assert(status==GGML_STATUS_SUCCESS);
            us[mode]=std::chrono::duration<double,std::micro>(end-begin).count();
            toggle(0);
            if (pattern==6) {
                for (int h=0;h<H;++h) {
                    auto * z=(const float *)res->data+h*D;
                    assert(z[0]==1.f/m && z[1]==2.f/m && z[2]==4.f/m && z[3]==float(m)*(1.f/m));
                }
            }
            if (!have) {
                assert(!mode);
                std::memcpy(ref.data(),res->data,ggml_nbytes(res));
                for (float x: ref) assert(std::isfinite(x));
                have=true;
            } else {
                auto * x=(const float *) res->data;
                for (size_t j=0;j<ref.size();++j) if (std::memcmp(&x[j],&ref[j],4)) ++wrong;
            }
        }
        const uint64_t used=calls()-start;
        printf("%d,%d,%d,%u,%d,%d,%.3f,%.3f,%zu,%zu,%llu\n",m,n,pattern,seed,t,first,us[0],us[1],ref.size(),wrong,(unsigned long long)used);
        fflush(stdout);
        assert(!wrong);
        assert(used==uint64_t(n<=16 && m>=1024 && (pattern<=3 || pattern==6)));
    }
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    ggml_cpu_init();
    toggle=(Switch)dlsym(RTLD_DEFAULT,"glimmer_fastkv_mode");
    calls=(Counter)dlsym(RTLD_DEFAULT,"glimmer_fastkv_calls");
    if (argc==2 && !std::strcmp(argv[1],"original")) dump=0;
    if (argc==2 && !std::strcmp(argv[1],"optimized")) dump=1;
    if (dump==0) assert(!toggle && !calls);
    else assert(toggle && calls);
    auto params=ggml_threadpool_params_default(4);
    pool=ggml_threadpool_new(&params);
    assert(pool);
    if (dump<0) puts("columns,queries,pattern,seed,pair,first,reference_us,fastkv_us,values,mismatches,dispatches");
    trial(513,1,0,0,521);
    trial(1025,17,0,0,532);
    trial(2048,3,4,0,543);
    trial(2048,3,5,0,554);
    trial(1025,1,0,0,565);
    trial(1117,3,1,0,576);
    trial(2111,9,2,0,587);
    trial(2345,14,3,0,598);
    if (argc==1 || std::strcmp(argv[1],"quick")) {
        trial(32768,1,0,4,1331);
        trial(32768,8,0,4,1338);
        trial(32768,16,0,4,1346);
        trial(141312,1,6,0,1940);
        trial(141312,12,0,4,1932);
    }
    ggml_threadpool_free(pool);
}
