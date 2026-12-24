#include "ggml.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <dlfcn.h>
#include "unpack.inc"
int main(){
    auto change=(void(*)(int))dlsym(RTLD_DEFAULT,"qdecode_dot");
    assert(change);
    ggml_cpu_init();
    std::mt19937 gen(214091);
    for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q6_K}){
        const auto *trait=ggml_get_type_traits(type);
        const auto *cpu=ggml_get_type_traits_cpu(type);
        assert(cpu->vec_dot_type==GGML_TYPE_Q8_K);
        long lanes=0,rows=0;
        for(int n:{256,2048,11008}){
            std::vector<uint8_t> x(ggml_row_size(type,n)),y(ggml_row_size(GGML_TYPE_Q8_K,n));
            std::vector<float> a(n),b(n),v(n);
            for(int rep=0;rep<1024;rep++){
                for(auto &byte:x)byte=uint8_t(gen());
                for(int j=0;j<n/256;j++){
                    // Test normal values, subnormals, signed zeros and scale extremes.
                    auto put=[&](int offset){
                        uint16_t bits=uint16_t(gen()%0x7c00);
                        if(rep%11==0)bits=0;
                        if(rep%13==0)bits=0x7bff;
                        if(rep%17==0)bits=1;
                        bits|=gen()&0x8000;memcpy(&x[offset],&bits,2);
                    };
                    if(type==GGML_TYPE_Q4_K){put(144*j);put(144*j+2);}
                    else put(210*j+208);
                }
                for(auto &f:v)f=float(int(gen()%10001)-5000)/128;
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(v.data(),y.data(),n);
                trait->to_float(x.data(),a.data(),n);
                (type==GGML_TYPE_Q4_K?unpack4:unpack6)(x.data(),b.data(),n);
                if(memcmp(a.data(),b.data(),4*n)){
                    for(int j=0;j<n;j++)if(memcmp(&a[j],&b[j],4)){
                        printf("unpack %d %d %d %a %a\n",type,rep,j,a[j],b[j]);return 1;
                    }
                }
                float original=0,modified=0;
                change(0);cpu->vec_dot(n,&original,0,x.data(),0,y.data(),0,1);
                change(3);cpu->vec_dot(n,&modified,0,x.data(),0,y.data(),0,1);
                if(memcmp(&original,&modified,4)){
                    printf("dot %d %d %a %a\n",type,rep,original,modified);return 2;
                }
                rows++;lanes+=n;
            }
        }
        printf("%s %ld unpacked floats and %ld dot products bitwise equal\n",trait->type_name,lanes,rows);
    }
}
