// Untimed correctness over unseen model samples and adversarial patterns.
#include "q4.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
using namespace nextcpu;
using namespace std;
static Panel worker;
static q4::State bias;
int main(){
    ggml_cpu_init();
    auto traits=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    assert(traits->nrows==2);
    auto dot=traits->vec_dot;
    auto from=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for(int b=-4096;b<=4064;b++){
        auto z=vdupq_n_s16(int16_t(b));
        assert(b==int(vget_lane_s8(vmovn_s16(z),0))+256*int(vget_lane_s8(vrshrn_n_s16(z,8),0)));
    }
    int n,rows,seed;string label,file;int64_t offset;
    cout<<"tensor,n,mode,rows,p,id,comparisons,differences,one_vs_two\n";
    while(cin>>label>>file>>n>>rows>>offset>>seed){
        const int nb=n/256;
        vector<block_q4_K>w(rows*nb);
        vector<block_q8_K>y(16*nb);
        vector<float>x(16*n);
        ifstream f(file,ios::binary);f.seekg(offset);f.read((char*)w.data(),w.size()*sizeof(w[0]));assert(f.good());
        mt19937 rng(seed);
        for(auto &v:x)v=int32_t(rng())*0x1p-30f;
        for(int i=0;i<16;i++)from(x.data()+i*n,y.data()+i*nb,n);
        for(int mode=0;mode<5;mode++){
            const int m=mode?18:rows,pitch=m+5;
            if(mode){
                for(auto &v:y){
                    v.d=mode==4?0.f:float(int(rng()%201)-100)*0.031f;
                    for(int i=0;i<16;i++){
                        int s=0;
                        for(int j=0;j<16;j++){
                            int q=mode==1?-128:mode==2?127:mode==3?int(rng()%256)-128:0;
                            v.qs[16*i+j]=int8_t(q);s+=q;
                        }
                        v.bsums[i]=int16_t(s);
                    }
                }
                if(mode==3)for(auto &v:w){
                    for(auto &b:v.scales)b=255;
                    for(auto &b:v.qs)b=uint8_t(rng());
                }
            }
            vector<float>ref(16*pitch,456.f),out(ref);
            for(int j=0;j<16;j+=2)for(int r=0;r<m;r+=2)
                dot(n,ref.data()+pitch*j+r,pitch,w.data()+r*nb,nb*sizeof(w[0]),y.data()+j*nb,nb*sizeof(y[0]),2);
            worker.reset();bias.reset();
            for(int p:{12,16,4,8}){
                int one_vs_two=0;
                for(int j=0;j<p;j++)for(int i=0;i<m;i++){
                    float z=0;
                    dot(n,&z,0,w.data()+i*nb,0,y.data()+j*nb,0,1);
                    one_vs_two+=memcmp(&z,ref.data()+pitch*j+i,4)!=0;
                }
                for(int id:{6,7}){
                    fill(out.begin(),out.end(),456.f);
                    for(int r=0;r<m;r+=16)
                        assert(q4::run(id,n,min(16,m-r),p,w.data()+r*nb,y.data(),out.data()+r,pitch,worker,bias));
                    assert(!memcmp(out.data(),ref.data(),p*pitch*4));
                    for(int i=p*pitch;i<16*pitch;i++)assert(out[i]==456.f);
                    cout<<label<<','<<n<<','<<mode<<','<<m<<','<<p<<','<<id<<','<<p*m<<",0,"<<one_vs_two<<'\n';
                }
            }
            assert(!q4::run(7,n,m,3,w.data(),y.data(),out.data(),pitch,worker,bias));
            assert(!q4::run(7,n,m-1,8,w.data(),y.data(),out.data(),pitch,worker,bias));
            assert(!q4::run(7,n,m,8,w.data(),y.data(),out.data(),m-1,worker,bias));
            assert(!q4::run(7,n,m,8,w.data(),nullptr,out.data(),pitch,worker,bias));
        }
    }
}
