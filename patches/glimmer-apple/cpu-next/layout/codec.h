// Reversible GGML IQ packet transform. Caller supplies little-endian GGML tables.
// This file uses C++ integer operations and no machine vector intrinsics.
#pragma once
#include <cstdint>
#include <cstring>
#include <algorithm>
namespace nextlayout {
inline constexpr int source(int k){return k==16?66:k==17?74:k==18?98:k==21?110:k==22?82:0;}
inline constexpr bool split(int k){return k==17||k==22;}
inline constexpr bool iq3(int k){return k==18||k==21;}
inline constexpr int stride(int id,int k){
    if(!source(k))return 0;
    if(id==42 && (k==16 || k==21))return source(k);
    if(id==40 || (id==41 && !iq3(k)))return (id==40?128:96)+(split(k)?18:10);
    return 0;
}
inline size_t bytes(int id,int kind,int n,int rows){
    if(rows<=0||rows%2||(n!=4096 && n!=6656 && n!=19968))return 0;
    return size_t(rows)*(n/256)*stride(id,kind);
}
template<class T> inline T load(const void *p){T u;std::memcpy(&u,p,sizeof(T));return u;}
template<class T> inline void put(void *p,T u){std::memcpy(p,&u,sizeof(T));}
#include "tuples.h"
struct Signs {
    uint64_t a[256]={};
    constexpr Signs(){
        for(int i=0;i<256;i++)for(int j=0;j<8;j++)a[i]|=uint64_t((i>>j)&1)<<(8*j);
    }
};
inline constexpr Signs bits{};
template<int K>
inline uint64_t code(const uint8_t *w,int g,int j,uint32_t meta) {
    int i=4*g+j;
    uint64_t grid,sign;
    if constexpr(K==16 || K==18)sign=ksigns64[(meta>>(7*j))&127]&0x0101010101010101ull;
    if constexpr(K==16)grid=iq2xxs_grid[w[2+8*g+j]];
    if constexpr(K==17){
        auto z=load<uint16_t>(w+2+2*i);
        grid=iq2xs_grid[z&511];sign=ksigns64[z>>9]&0x0101010101010101ull;
    }
    if constexpr(K==22){
        grid=iq2s_grid[w[2+i]+256*((w[66+g]>>(j*2))&3)];sign=bits.a[w[34+i]];
    }
    if constexpr(K==18)grid=iq3xxs_grid[w[2+i*2]]|(uint64_t(iq3xxs_grid[w[3+i*2]])<<32);
    if constexpr(K==21) {
        int h=w[66+g]>>(2*j);
        grid=iq3s_grid[w[2+i*2]+256*(h&1)]|(uint64_t(iq3s_grid[w[3+i*2]+128*(h&2)])<<32);
        sign=bits.a[w[74+i]];
    }
    if constexpr(iq3(K))return ((grid>>(K==21?1:3))&0x0707070707070707ull)|(sign<<3);
    else return ((grid>>4)&0x0303030303030303ull)|(sign<<2);
}
template<int K,bool three>
inline void encode(int rows,int nb,const uint8_t* w,uint8_t* p){
    constexpr int G=split(K)?16:8, D=three?192:256;
    for(int r=0;r<rows;r+=2)for(int b=0;b<nb;b++,p+=D+2*G+4)for(int z=0;z<2;z++){
        auto a=w+(size_t(r+z)*nb+b)*source(K);
        std::memcpy(p+D+2*G+2*z,a,2);
        for(int g=0;g<8;g++){
            uint32_t m=0;
            if constexpr(K==16||K==18) {
                m=load<uint32_t>(a+(K==16?6+8*g:66+4*g));p[D+2*g+z]=1+2*(m>>28);
            }
            if constexpr(K==21)p[D+2*g+z]=1+2*((a[106+g/2]>>((g%2)*4))&15);
            if constexpr(split(K)){
                int s=a[(K==17?66:74)+g];
                p[D+4*g+z]=1+2*(s&15);p[D+4*g+2+z]=1+2*(s>>4);
            }
            auto u=code<K>(a,g,0,m),v=code<K>(a,g,1,m),j=code<K>(a,g,2,m),t=code<K>(a,g,3,m);
            if constexpr(three){
                uint64_t x=(u<<2)|(v<<5)|(j&0x0303030303030303ull);
                uint64_t y=(t<<1)|((j>>2)&0x0101010101010101ull);
                put(p+24*g+z*8,x);
                if(z)y=load<uint64_t>(p+24*g+16)|(y<<4);
                put(p+24*g+16,y);
            }else{
                put(p+32*g+z*8,u|(v<<4));put(p+32*g+16+z*8,j|(t<<4));
            }
        }
    }
}
inline bool prepare(int id,int k,int n,int rows,const void* raw,void* packed){
    if(!raw||!packed||raw==packed||!bytes(id,k,n,rows))return false;
    auto a=static_cast<const uint8_t*>(raw);auto p=static_cast<uint8_t*>(packed);
if(id==42){
        if(k==16)tuples<16,false>(rows,n/256,a,p);else tuples<21,false>(rows,n/256,a,p);
        return true;
    }
#define LAYOUT_PACK(K) case K: if(id==41)encode<K,true>(rows,n/256,a,p);else encode<K,false>(rows,n/256,a,p);break
    switch(k){LAYOUT_PACK(16);LAYOUT_PACK(17);LAYOUT_PACK(18);LAYOUT_PACK(21);LAYOUT_PACK(22);default:return false;}
#undef LAYOUT_PACK
    return true;
}
template<class T,size_t N> inline int search(const T(&grid)[N],T v){
    auto it=std::lower_bound(grid,grid+N,v);
    return it!=grid+N && *it==v?int(it-grid):-1;
}
inline bool restore(int id,int k,int n,int rows,const void* packed,void* raw){
    if(!raw||!packed||raw==packed||!bytes(id,k,n,rows))return false;
    auto dst=static_cast<uint8_t*>(raw);auto p=static_cast<const uint8_t*>(packed);
    if(id==42){
        if(k==16)tuples<16,true>(rows,n/256,p,dst);else tuples<21,true>(rows,n/256,p,dst);
        return true;
    }
    const int D=id==41?192:256,G=split(k)?16:8,nb=n/256;
    const uint8_t iq2[]={8,25,43},iq3x[]={4,12,20,28,36,44,52,62};
    for(int r=0;r<rows;r+=2)for(int b=0;b<nb;b++,p+=D+2*G+4)for(int z=0;z<2;z++){
        auto w=dst+(size_t(r+z)*nb+b)*source(k);
        std::memset(w,0,source(k));std::memcpy(w,p+D+2*G+z*2,2);
        for(int g=0;g<8;g++){
            uint32_t meta=0;
            for(int h=0;h<G/8;h++){
                int s=p[D+2*(g*(G/8)+h)+z];
                if(!(s&1)||s>31)return false;
                if(k==16||k==18)meta=uint32_t(s>>1)<<28;
                if(k==21)w[106+g/2]|=(s>>1)<<((g%2)*4);
                if(split(k))w[(k==17?66:74)+g]|=(s>>1)<<(4*h);
            }
            for(int j=0;j<4;j++){
                uint64_t grid=0;unsigned sign=0;
                for(int t=0;t<8;t++){
                    int v;
                    if(id==40)v=(p[32*g+16*(j/2)+8*z+t]>>(4*(j%2)))&15;
                    else {
                        int x=p[24*g+8*z+t],y=(p[24*g+16+t]>>(4*z))&15;
                        v=j==0?(x>>2)&7:j==1?x>>5:j==2?(x&3)+4*(y&1):y>>1;
                    }
                    if(!iq3(k)&&((v&3)==3||v>6))return false;
                    sign|=unsigned(v>>(iq3(k)?3:2))<<t;
                    int q=iq3(k)?(k==21?1+2*(v&7):iq3x[v&7]):iq2[v&3];
                    grid|=uint64_t(q)<<(8*t);
                }
                if(k<=18 && __builtin_parity(sign))return false;
                if(k==16 || k==18)meta|=(sign&127u)<<(7*j);
                int i=4*g+j;
                if(!iq3(k)){
                    int ix=k==16?search(iq2xxs_grid,grid):k==17?search(iq2xs_grid,grid):search(iq2s_grid,grid);
                    if(ix<0)return false;
                    if(k==16)w[2+8*g+j]=ix;
                    if(k==17)put(w+2+2*i,uint16_t(ix+512*(sign&127)));
                    if(k==22){w[2+i]=ix;w[66+g]|=(ix>>8)<<(2*j);w[34+i]=sign;}
                }else{
                    for(int a=0;a<2;a++){
                        uint32_t q=grid>>(32*a);
                        int ix=k==18?search(iq3xxs_grid,q):search(iq3s_grid,q);
                        if(ix<0)return false;
                        w[2+i*2+a]=ix;
                        if(k==21)w[66+g]|=(ix>>8)<<(2*j+a);
                    }
                    if(k==21)w[74+i]=sign;
                }
            }
            if(k==16 || k==18)put(w+(k==16?6+8*g:66+4*g),meta);
        }
    }
    return true;
}
}
