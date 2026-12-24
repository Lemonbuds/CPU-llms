// Diagnostics on small slices of the local Glimmer IQ weights. No generation.
#include "ggml-cpu.h"
#include "gguf.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using Clock=std::chrono::steady_clock;
void check(bool value,const char * test) {
    if(!value) { std::fprintf(stderr,"Failure at %s\n",test); std::exit(2); }
}

int main(int argc,char **argv) {
    check(argc==2,"GGUF argument");
    ggml_cpu_init();
    using Switch=void(*)(int);
    using Counter=uint64_t(*)();
    auto mode=(Switch)dlsym(RTLD_DEFAULT,"glimmer_sgemm_mode");
    auto calls=(Counter)dlsym(RTLD_DEFAULT,"glimmer_sgemm_calls");
    auto fallbacks=(Counter)dlsym(RTLD_DEFAULT,"glimmer_sgemm_fallbacks");
    check(mode && calls && fallbacks,"private CPU dispatch");
    auto gg=gguf_init_from_file(argv[1],{true,nullptr});
    check(gg && gguf_get_n_tensors(gg)==731,"GGUF");
    int fd=open(argv[1],O_RDONLY);
    struct stat st{};
    check(fd>=0 && !fstat(fd,&st) && st.st_size==10740580128LL,"model size");
    auto file=(unsigned char*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    check(file!=MAP_FAILED,"model map");
    auto conf=ggml_threadpool_params_default(4);
    auto pool=ggml_threadpool_new(&conf);
    check(pool,"thread pool");
    std::mt19937 gen(419);
    struct Case {const char *name; int positions;};
    const Case cases[]={
        {"blk.0.attn_gate.weight",256}, {"blk.0.ffn_down.weight",256},
        {"blk.12.ffn_gate.weight",256}, {"blk.40.ffn_down.weight",256},
        {"blk.0.attn_gate.weight",1024}, {"blk.40.ffn_down.weight",1024},
        {"blk.0.attn_gate.weight",16}
    };
    std::puts("tensor,type,width,rows,positions,pair,first,neon_us,accelerate_us,mismatches,max_abs_error,dispatch,fallback_rows");
    for(auto item:cases) {
        int id=gguf_find_tensor(gg,item.name);
        check(id>=0,"tensor name");
        auto type=gguf_get_tensor_type(gg,id);
        const int positions=item.positions,rows=512,n=gguf_get_tensor_ne(gg,id)[0];
        check(rows<=gguf_get_tensor_ne(gg,id)[1],"tensor height");
        size_t offset=gguf_get_data_offset(gg)+gguf_get_tensor_offset(gg,id);
        check(offset+rows*ggml_row_size(type,n)<=size_t(st.st_size),"tensor extent");
        size_t size=ggml_row_size(type,n)*rows+size_t(n+rows)*positions*4+(8<<20);
        auto ctx=ggml_init({size,nullptr,false});
        auto x=ggml_new_tensor_2d(ctx,type,n,rows);
        auto a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,positions);
        memcpy(x->data,file+offset,ggml_nbytes(x));
        auto act=(float*)a->data;
        for(int t=0;t<positions;++t) for(int j=0;j<n;++j)
            act[t*n+j]=t==0 ? 0.f : t==1 ? (j%2 ? -1.f : 1.f) : int32_t(gen())*0x1p-30f;
        auto c=ggml_mul_mat(ctx,x,a);
        auto graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,c);
        auto plan=ggml_graph_plan(graph,4,pool);
        std::vector<unsigned char> scratch(plan.work_size);
        plan.work_data=scratch.data();
        std::vector<float> ref(rows*positions);
        for(int pair=-1;pair<4;++pair) {
            double wall[2]={};
            int bad=0; float error=0;
            auto before=calls(),slow=fallbacks();
            for(int j=0;j<2;++j) {
                int which=pair<0?j:(pair+j)%2;
                mode(which);
                memset(c->data,0xff,ggml_nbytes(c));
                auto start=Clock::now();
                check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"graph");
                wall[which]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                auto values=(const float *)c->data;
                if(pair<0 && !which) memcpy(ref.data(),values,ggml_nbytes(c));
                for(size_t i=0;i<ref.size();++i) {
                    check(std::isfinite(values[i]),"nonfinite output");
                    if(memcmp(&ref[i],&values[i],4)) ++bad;
                    error=std::max(error,std::abs(values[i]-ref[i]));
                }
            }
            check(calls()-before==(positions>=256),"dispatch count");
            printf("%s,%s,%d,%d,%d,%d,%s,%.3f,%.3f,%d,%.9g,%llu,%llu\n",
                   item.name,ggml_type_name(type),n,rows,positions,pair,pair<0 || pair%2==0?"neon":"accelerate",
                   wall[0],wall[1],bad,error,(unsigned long long)(calls()-before),(unsigned long long)(fallbacks()-slow));
            fflush(stdout);
            check(bad==0,"changed outputs");
        }
        ggml_free(ctx);
    }
    ggml_threadpool_free(pool);
    gguf_free(gg);
    munmap(file,st.st_size);
    close(fd);
}
