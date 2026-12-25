#pragma once
#include "../pair.h"
#include "codec.h"
namespace nextlayout {
// AArch64 little-endian NEON + I8MM execution. Use bytes and prepare before run.
struct Group {int8x16_t q[4];};
inline int8x16_t dictionary(int kind){
    if(kind==18)return int8x16_t{4,12,20,28,36,44,52,62,-4,-12,-20,-28,-36,-44,-52,-62};
    if(kind==21)return int8x16_t{1,3,5,7,9,11,13,15,-1,-3,-5,-7,-9,-11,-13,-15};
    return int8x16_t{8,25,43,0,-8,-25,-43,0,8,25,43,0,-8,-25,-43,0};
}
template<bool three>
inline Group decode(const uint8_t *p,int8x16_t table){
    auto x=vld1q_u8(p);
    if constexpr(three){
        auto tail=vld1_u8(p+16);
        auto y=vcombine_u8(tail,vshr_n_u8(tail,4));
        auto a=vandq_u8(vshrq_n_u8(x,2),vdupq_n_u8(7));
        auto b=vshrq_n_u8(x,5);
        auto c=vorrq_u8(vandq_u8(x,vdupq_n_u8(3)),vandq_u8(vshlq_n_u8(y,2),vdupq_n_u8(4)));
        auto d=vandq_u8(vshrq_n_u8(y,1),vdupq_n_u8(7));
        return {{vqtbl1q_s8(table,a),vqtbl1q_s8(table,b),vqtbl1q_s8(table,c),vqtbl1q_s8(table,d)}};
    }else{
        auto y=vld1q_u8(p+16);
        auto lo=[&](uint8x16_t v){return vqtbl1q_s8(table,vandq_u8(v,vdupq_n_u8(15)));};
        auto hi=[&](uint8x16_t v){return vqtbl1q_s8(table,vshrq_n_u8(v,4));};
        return {{lo(x),hi(x),lo(y),hi(y)}};
    }
}
inline int32x4_t s4(const uint8_t *p){return int32x4_t{p[0],p[0],p[1],p[1]};}
#include "tuple_arm.h"
template<int C,bool two,bool three,int tuplekind=0>
__attribute__((noinline)) inline void project(int kind,int nb,int rows,const uint8_t* p,const block_q8_K* x,float* out,size_t pitch,const paired::Two* panel){
    constexpr int D=three?192:256, B=tuplekind?source(tuplekind)*2:D+4+(two?32:16);
    auto table=dictionary(kind);
    const float gain=kind==21?1.f:kind==18?.25f:.125f;
    for(int r=0;r<rows;r+=2){
        float32x4_t sum[C?C:1]={};
        for(int b=0;b<nb;b++,p+=B){
            int32x4_t z[C?C:1]={};
            for(int g=0;g<8;g++){
                Group v;int32x4_t f;
                auto sc=p+(tuplekind?0:D+(two?4:2)*g);
                if constexpr(tuplekind)v=read_tuples<tuplekind>(p,g,f);
                else { v=decode<three>(p+(D/8)*g,table);f=s4(sc); }
                if constexpr(C==0){
                    auto pair=[&](int i,int32x4_t acc){
                        auto q=vreinterpretq_s64_s8(vld1q_s8(x[b].qs+32*g+8*i));
                        auto a=vreinterpretq_s8_s64(vzip1q_s64(q,q));
                        auto h=vreinterpretq_s8_s64(vzip2q_s64(q,q));
                        return vdotq_s32(vdotq_s32(acc,v.q[i],a),v.q[i+1],h);
                    };
                    auto a=pair(0,vdupq_n_s32(0));
                    if constexpr(two)z[0]=vmlaq_s32(vmlaq_s32(z[0],a,f),pair(2,vdupq_n_s32(0)),s4(sc+2));
                    else z[0]=vmlaq_s32(z[0],pair(2,a),f);
                } else {
                    auto y=panel+(b*16+2*g)*C;
                    #pragma clang loop unroll(full)
                    for(int j=0;j<C;j++){
                        auto a=vmmlaq_s32(vdupq_n_s32(0),v.q[0],y[j].low);
                        a=vmmlaq_s32(a,v.q[1],y[j].high);
                        auto c=vmmlaq_s32(two?vdupq_n_s32(0):a,v.q[2],y[j+C].low);
                        c=vmmlaq_s32(c,v.q[3],y[j+C].high);
                        if constexpr(two)z[j]=vmlaq_s32(vmlaq_s32(z[j],a,f),c,s4(sc+2));
                        else z[j]=vmlaq_s32(z[j],c,f);
                    }
                }
            }
            float d0=load<__fp16>(p+B-4),d1=load<__fp16>(p+B-2);
            auto w=float32x4_t{d0,d0,d1,d1};
            #pragma clang loop unroll(full)
            for(int j=0;j<(C?C:1);j++){
                float32x2_t u={x[b+2*j*nb].d,x[b+(2*j+(C?1:0))*nb].d};
                if constexpr(!C)z[j]=vpaddq_s32(z[j],z[j]);
                if constexpr(!C)w=float32x4_t{d0,d1,d0,d1};
                sum[j]=vfmaq_f32(sum[j],vmulq_f32(w,vcombine_f32(u,u)),vcvtq_f32_s32(z[j]));
            }
        }
        for(int j=0;j<(C?C:1);j++){
            auto y=vmulq_n_f32(sum[j],gain);
            auto a=vget_low_f32(y),b=vget_high_f32(y);
            if constexpr(!C)vst1_f32(out+r,a);
            else {
                vst1_f32(out+r+2*j*pitch,vuzp1_f32(a,b));
                vst1_f32(out+r+(2*j+1)*pitch,vuzp2_f32(a,b));
            }
        }
    }
}
template<int C>
inline void route(int id,int kind,int nb,int rows,const uint8_t* p,const block_q8_K* x,float* dst,size_t pitch,paired::Two* panel,bool ready){
    if constexpr(C>0)if(!ready)paired::pack<C>(x,nb,panel);
    if(id==42){
        if(kind==16)project<C,false,false,16>(kind,nb,rows,p,x,dst,pitch,panel);
        else project<C,false,false,21>(kind,nb,rows,p,x,dst,pitch,panel);
    }else if(id==40){
        if(split(kind))project<C,true,false>(kind,nb,rows,p,x,dst,pitch,panel);
        else project<C,false,false>(kind,nb,rows,p,x,dst,pitch,panel);
    }else{
        if(split(kind))project<C,true,true>(kind,nb,rows,p,x,dst,pitch,panel);
        else project<C,false,true>(kind,nb,rows,p,x,dst,pitch,panel);
    }
}
inline bool run(int id,int kind,int n,int rows,int width,const void* packed,const void* q8,float* dst,size_t pitch,paired::Two* tmp,bool panel_ready=false){
    if(!bytes(id,kind,n,rows)||!packed||!q8||!dst||pitch<size_t(rows)||(width!=1&&!tmp))return false;
    auto p=static_cast<const uint8_t*>(packed);
    auto x=static_cast<const block_q8_K*>(q8);
#define LAYOUT_CASE(W) case W:route<W/2>(id,kind,n/256,rows,p,x,dst,pitch,tmp,panel_ready);return true
    switch(width){LAYOUT_CASE(1);LAYOUT_CASE(4);LAYOUT_CASE(8);LAYOUT_CASE(12);LAYOUT_CASE(16);default:return false;}
#undef LAYOUT_CASE
}
}
