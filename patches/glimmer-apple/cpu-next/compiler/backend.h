// b13550 Arm64+dotprod+i8mm. A Panel belongs to one worker during one
// immutable operation. Reset before every operation, even at identical pointers.
#pragma once
#include "../pair.h"
#include <cstdint>
#include <cstddef>
namespace nextcpu {
constexpr bool legal_k(int n){return n==4096 || n==6656 || n==19968;}
constexpr bool legal_p(int p){return p==4 || p==8 || p==12 || p==16;}
struct alignas(128) Panel {
    paired::Two scratch[19968*16/sizeof(paired::Two)];
    float32x2_t scales[78*8];
    bool ready=false;
    const void *address=nullptr;
    int k=0,p=0;
    uint32_t packs=0;
    void reset(){address=nullptr;k=p=0;packs=0;}
    paired::Two *get(int n,int width,const void *q8){
        if(!q8 || !legal_k(n) || !legal_p(width) || uintptr_t(q8)%alignof(block_q8_K))return nullptr;
        if(address==q8 && width==p && n==k)return scratch;
        auto src=static_cast<const block_q8_K *>(q8);
        switch(width){
#define WIDTH(P) case P:paired::pack<P/2>(src,n/256,scratch);break
        WIDTH(4);WIDTH(8);WIDTH(12);WIDTH(16);
#undef WIDTH
        }
        address=q8;k=n;p=width;ready=false;++packs;
        return scratch;
    }
    const float32x2_t *gains(){
        if(!address)return nullptr;
        if(!ready){
            const auto *q=static_cast<const block_q8_K *>(address);
            const int nb=k/256;
            for(int i=0;i<nb;i++)for(int j=0;j<p/2;j++)
                scales[i*(p/2)+j]=float32x2_t{q[i+2*j*nb].d,q[i+(2*j+1)*nb].d};
            ready=true;
        }
        return scales;
    }
};
struct alignas(64) Signs {
    uint64_t x[256]{};
    constexpr Signs(){
        for(int i=0;i<256;i++)for(int j=0;j<8;j++)
            x[i]|=uint64_t((i>>j)&1?255:1)<<(j*8);
    }
};
inline constexpr Signs signs;
static_assert(sizeof(block_iq3_s)==110 && sizeof(block_iq2_s)==82);
template<class T> inline uint64_t tuple(const T &w,int g,int j) {
    if constexpr(std::is_same_v<T,block_iq3_s>){
        auto q=w.qs+8*g+2*j;
        int h=w.qh[g]>>(2*j);
        return uint64_t(iq3s_grid[q[0]+((h&1)<<8)]) | (uint64_t(iq3s_grid[q[1]+((h&2)<<7)])<<32);
    }else return iq2s_grid[w.qs[g*4+j]+(((w.qh[g]>>(2*j))&3)<<8)];
}
template<class T> inline const uint8_t *mask(const T &x) {
    if constexpr(std::is_same_v<T,block_iq3_s>)return x.signs;
    else return x.qs+32;
}
template<class T> inline paired::Pair direct(const T *a,int nb,int g) {
    auto b=a+nb;
    paired::Pair result{};
    if constexpr(std::is_same_v<T,block_iq3_s>){
        int shift=4*(g&1);
        result.s[0]=paired::scales((a->scales[g/2]>>shift)&15,(b->scales[g/2]>>shift)&15);
    } else {
        result.s[0]=paired::scales(a->scales[g]&15,b->scales[g]&15);
        result.s[1]=paired::scales(a->scales[g]>>4,b->scales[g]>>4);
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++){
        auto s=uint64x2_t{signs.x[mask(*a)[4*g+j]],signs.x[mask(*b)[4*g+j]]};
        auto q=uint64x2_t{tuple(*a,g,j),tuple(*b,g,j)};
        result.a[j]=vmulq_s8(vreinterpretq_s8_u64(s),vreinterpretq_s8_u64(q));
    }
    return result;
}
}
#include "rewrite.h"
namespace nextcpu {
#include "schedule.inc"
template<int C,class T,int DEC=0,bool GAINS=false,bool REWRITE=false>
__attribute__((noinline)) inline void project(const T *w,int nb,int rows,const block_q8_K *q,
                                      const paired::Two *y,float *dst,size_t pitch,const float32x2_t *gains=nullptr){
    constexpr bool split=std::is_same_v<T,block_iq2_s> || std::is_same_v<T,block_iq2_xs>;
    constexpr bool xxs=std::is_same_v<T,block_iq2_xxs>;
    constexpr float last=split?.125f:xxs?.25f:std::is_same_v<T,block_iq3_xxs>?.5f:1.0f;
    for(int r=0;r<rows;r+=2) {
        float32x4_t acc[C]={};
        for(int i=0;i<nb;i++){
            auto at=w+r*nb+i;
            int32x4_t z[C]={};
            for(int g=0;g<8;g++){
                paired::Pair v;
                if constexpr(std::is_same_v<T,block_iq3_s> || std::is_same_v<T,block_iq2_s>)v=rewrite<DEC>(at,nb,g);
                else v=paired::decode<false>(at,nb,g);
                auto a=y+(16*i+g*2)*C;
                if constexpr(REWRITE) {
                    Update<split?22:21,C>::apply(z,v,a);
                }else{
                #pragma clang loop unroll(full)
                for(int j=0;j<C;j++){
                    auto lo=vmmlaq_s32(vdupq_n_s32(0),v.a[0],a[j].low);
                    lo=vmmlaq_s32(lo,v.a[1],a[j].high);
                    auto hi=vmmlaq_s32(split?vdupq_n_s32(0):lo,v.a[2],a[j+C].low);
                    hi=vmmlaq_s32(hi,v.a[3],a[j+C].high);
                    if constexpr(split)z[j]=vmlaq_s32(vmlaq_s32(z[j],lo,v.s[0]),hi,v.s[1]);
                    else z[j]=vmlaq_s32(z[j],hi,v.s[0]);
                }
                }
            }
            __fp16 f,g;
            std::memcpy(&f,&at[0].d,2);std::memcpy(&g,&at[nb].d,2);
            auto scale=vcombine_f32(vdup_n_f32(f),vdup_n_f32(g));
            #pragma clang loop unroll(full)
            for(int j=0;j<C;j++){
                float32x2_t dq=GAINS?gains[i*C+j]:float32x2_t{q[i+2*j*nb].d,q[i+(2*j+1)*nb].d};
                auto dot=vcvtq_f32_s32(z[j]);
                if constexpr(xxs || std::is_same_v<T,block_iq3_xxs>)dot=vmulq_n_f32(dot,.5f);
                acc[j]=vfmaq_f32(acc[j],vmulq_f32(scale,vcombine_f32(dq,dq)),dot);
            }
        }
        for(int j=0;j<C;j++){
            auto a=vmulq_n_f32(acc[j],last);
            vst1_f32(dst+r+2*j*pitch,vuzp1_f32(vget_low_f32(a),vget_high_f32(a)));
            vst1_f32(dst+r+(2*j+1)*pitch,vuzp2_f32(vget_low_f32(a),vget_high_f32(a)));
        }
    }
}
template<class T,int DEC=0,bool GAINS=false,bool REWRITE=false> inline bool route(int n,int rows,int p,const void *x,const block_q8_K *q,
                                    paired::Two *y,float *dst,size_t pitch,const float32x2_t *gains=nullptr) {
    switch(p){
#define WIDTH(P) case P:project<P/2,T,DEC,GAINS,REWRITE>(static_cast<const T*>(x),n/256,rows,q,y,dst,pitch,gains);return true
    WIDTH(4);WIDTH(8);WIDTH(12);WIDTH(16);
#undef WIDTH
    default:return false;
    }
}
inline bool run(int id,int kind,int n,int rows,int width,const void *weights,const void *q8,
                float *dst,size_t pitch,Panel &worker){
    if(id<1 || id>5 || (id==3&&!book.valid) || (id>1&&kind!=21&&kind!=22) || !weights || !q8 || !dst || rows<=0 || rows%2 || pitch<size_t(rows) ||
       !legal_k(n) || !legal_p(width) || rows>INT32_MAX/(n/256) || pitch>SIZE_MAX/(width*sizeof(float)) ||
       uintptr_t(weights)%2 || uintptr_t(dst)%alignof(float) ||
       !(kind==16||kind==17||kind==18||kind==21||kind==22))return false;
    const auto *q=static_cast<const block_q8_K*>(q8);
    auto y=worker.get(n,width,q8);
    if(!y)return false;
    if(id>1){
        auto gains=worker.gains();
        if(id==5){
            if(kind==21)return route<block_iq3_s,2,true,true>(n,rows,width,weights,q,y,dst,pitch,gains);
            if(kind==22)return route<block_iq2_s,2,true,true>(n,rows,width,weights,q,y,dst,pitch,gains);
        }
#define NEW(K,T,V,D) if(kind==K && id==V)return route<T,D,true>(n,rows,width,weights,q,y,dst,pitch,gains)
        NEW(21,block_iq3_s,2,0);NEW(22,block_iq2_s,2,0);
        NEW(21,block_iq3_s,3,1);NEW(22,block_iq2_s,3,1);
        NEW(21,block_iq3_s,4,2);NEW(22,block_iq2_s,4,2);
#undef NEW
        return false;
    }
    switch(kind){
#define KIND(K,T) case K:return route<T>(n,rows,width,weights,q,y,dst,pitch)
    KIND(16,block_iq2_xxs);KIND(17,block_iq2_xs);KIND(18,block_iq3_xxs);
    KIND(21,block_iq3_s);KIND(22,block_iq2_s);
#undef KIND
    default:return false;
    }
}
}
