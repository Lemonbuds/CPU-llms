// Exact dictionary factoring. The 3-valued alphabet in b13550 IQ2_S
// produces 81 possible magnitude words of four coordinates.
#pragma once
namespace nextcpu {
struct alignas(64) Dictionary {
    uint32_t d3[8192],d2[81*16];
    uint8_t map2[1024][2];
    bool valid=true;
    static uint32_t apply(uint32_t word,int signs){
        uint32_t out=0;
        for(int i=0;i<4;i++) {
            int v=(word>>(i*8))&255;
            out|=uint32_t(uint8_t((signs>>i)&1?-v:v))<<(i*8);
        }
        return out;
    }
    Dictionary(){
        for(int i=0;i<512;i++)for(int s=0;s<16;s++)d3[i+512*s]=apply(iq3s_grid[i],s);
        for(int i=0;i<1024;i++)for(int j=0;j<2;j++){
            uint32_t word=uint32_t(iq2s_grid[i]>>(32*j));
            int index=0;
            for(int b=0;b<4;b++){
                int code=(word>>(8*b))&255;
                if(code!=8&&code!=25&&code!=43)valid=false;
                index=3*index+(code==8?0:code==25?1:2);
            }
            map2[i][j]=uint8_t(index);
            for(int s=0;s<16;s++)d2[16*index+s]=apply(word,s);
        }
    }
};
inline const Dictionary book;
template<class T> inline uint64_t folded(const T &w,int g,int j) {
    auto sign=mask(w)[4*g+j];
    int hi=w.qh[g]>>(2*j);
    if constexpr(std::is_same_v<T,block_iq3_s>){
        auto q=w.qs+8*g+2*j;
        auto a=book.d3[q[0]+((hi&1)<<8)+((sign&15)<<9)];
        auto b=book.d3[q[1]+((hi&2)<<7)+((sign>>4)<<9)];
        return a|(uint64_t(b)<<32);
    }else{
        auto ids=book.map2[w.qs[4*g+j]+((hi&3)<<8)];
        auto a=book.d2[16*ids[0]+(sign&15)],b=book.d2[16*ids[1]+(sign>>4)];
        return a|(uint64_t(b)<<32);
    }
}
template<class T> inline uint8x16_t signpair(const T *w,int nb,int g) {
    uint32_t a,b;
    std::memcpy(&a,mask(w[0])+4*g,4);
    std::memcpy(&b,mask(w[nb])+4*g,4);
    return vreinterpretq_u8_u32(uint32x4_t{a,b,0,0});
}
template<int DEC,class T> inline paired::Pair rewrite(const T *w,int nb,int g){
    if constexpr(DEC==0)return direct(w,nb,g);
    auto b=w+nb;
    paired::Pair v{};
    if constexpr(std::is_same_v<T,block_iq3_s>){
        int shift=4*(g&1);
        v.s[0]=paired::scales((w->scales[g/2]>>shift)&15,(b->scales[g/2]>>shift)&15);
    }else{
        v.s[0]=paired::scales(w->scales[g]&15,b->scales[g]&15);
        v.s[1]=paired::scales(w->scales[g]>>4,b->scales[g]>>4);
    }
    auto signs_all=signpair(w,nb,g);
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++){
        if constexpr(DEC==1){
            auto pair=uint64x2_t{folded(*w,g,j),folded(*b,g,j)};
            v.a[j]=vreinterpretq_s8_u64(pair);
        }else{
            auto pair=uint64x2_t{tuple(*w,g,j),tuple(*b,g,j)};
            auto bytes=vreinterpretq_s8_u64(pair);
            const uint8x16_t bits={1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
            auto pick=vcombine_u8(vdup_n_u8(j),vdup_n_u8(4+j));
            auto neg=vtstq_u8(vqtbl1q_u8(signs_all,pick),bits);
            v.a[j]=vbslq_s8(neg,vnegq_s8(bytes),bytes);
        }
    }
    return v;
}
}
