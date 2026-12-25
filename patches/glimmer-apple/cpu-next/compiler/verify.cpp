#include "backend.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
static nextcpu::Panel worker;
int main(){
    ggml_cpu_init();
    mt19937 rng(312851);
    size_t checked=0,total=0;
    // Reused same pointers, deliberately shifted relative to SIMD alignment.
    const int m=18,pitch=m+5;
    vector<uint8_t>raw(m*78*110+2);
    auto w=raw.data()+2;
    vector<block_q8_K>ys(16*78+1);
    auto q=ys.data()+1;
    vector<float>out(16*pitch+3),ref(out);
    for(int t:{16,17,18,21,22})for(int k:{4096,6656,19968}){
        auto kind=ggml_type(t);
        auto dot=ggml_get_type_traits_cpu(kind)->vec_dot;
        int stride=ggml_row_size(kind,k),nb=k/256;
        for(int mode=0;mode<5;mode++){
            for(int i=0;i<m*stride;i++)w[i]=mode==1?0xff:mode==2?0:rng()&255;
            for(int i=0;i<m*nb;i++){
                uint16_t h=(rng()&0x83ff)|0x3800;
                memcpy(w+i*(stride/nb),&h,2);
            }
            for(int i=0;i<16*nb;i++){
                q[i].d=float(int(rng()%200)-100)*0.003f;
                for(int j=0;j<256;j++)q[i].qs[j]=mode==0?int(rng()%256)-128:mode==1?-128:mode==2?127:mode==3?(j&1?-128:127):0;
            }
            fill(ref.begin(),ref.end(),197.f);
            for(int p=0;p<16;p++)for(int r=0;r<m;r++){
                dot(k,&ref[1+p*pitch+r],0,w+r*stride,0,q+p*nb,0,1);
                assert(isfinite(ref[1+p*pitch+r]));
            }
            worker.reset();
            for(int p:{16,8,12,4}){
                const auto before=worker.packs;
                for(int id:{1,2,3,4
#ifdef CHECK_EXTRA
                ,CHECK_EXTRA
#endif
                }){
                    if(t<21&&id>1)continue;
                    fill(out.begin(),out.end(),197.f);
                    for(int r:{0,2}) {
                        int rows=r?16:2;
                        bool ok=nextcpu::run(id,t,k,rows,p,w+r*stride,q,out.data()+1+r,pitch,worker);
                        assert(ok);
                        assert(worker.packs==before+1);
                    }
                    if(memcmp(out.data(),ref.data(),(p*pitch+1)*4)){
                        cerr<<"FAIL "<<t<<" "<<k<<" "<<p<<" "<<id<<" "<<mode<<endl;
                        return 1;
                    }
                    for(size_t j=p*pitch+1;j<out.size();j++)assert(out[j]==197.f);
                    total+=p*m;checked++;
                }
            }
        }
    }
    auto bad=[&](int id,int k,int n,int rows,int width,const void *raw,const void *q8,size_t pitch) {
        assert(!nextcpu::run(id,k,n,rows,width,raw,q8,out.data(),pitch,worker));
    };
    for(int p:{-1,0,1,2,3,5,7,11,13,15,17,33})bad(1,21,6656,16,p,w,q,17);
    bad(1,22,256,16,8,w,q,17);bad(1,22,6656,15,8,w,q,17);bad(1,22,6656,16,8,w,q,15);
    bad(1,22,6656,16,8,w+1,q,17);bad(1,22,6656,16,8,w,nullptr,17);
    bad(1,22,6656,16,8,nullptr,q,17);bad(99,22,6656,16,8,w,q,17);
    bad(1,23,6656,16,8,w,q,17);bad(1,22,6656,16,8,w,q,SIZE_MAX);
    cout<<"PASS "<<checked<<" calls in two strips, "<<total<<" output comparisons, 22 guard rejections"<<endl;
}
