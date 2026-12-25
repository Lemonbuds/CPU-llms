// Same-size little-endian signed tuple packets. Included in namespace nextlayout.
template<int K,bool unpack>
inline void tuples(int rows,int nb,const uint8_t* input,uint8_t* output){
    constexpr int B=source(K);
    for(int r=0;r<rows;r+=2)for(int b=0;b<nb;b++)for(int z=0;z<2;z++){
        auto ro=(size_t(r+z)*nb+b)*B, po=(size_t(r)*nb+2*b)*B;
        auto w=input+(unpack?po:ro);auto p=output+(unpack?ro:po);
        if constexpr(unpack){
            std::memset(p,0,B);std::memcpy(p,w+2*B-4+z*2,2);
        }else std::memcpy(p+2*B-4+z*2,w,2);
        for(int g=0;g<8;g++){
            if constexpr(K==16){
                if constexpr(!unpack){
                    auto meta=load<uint32_t>(w+6+8*g);
                    uint64_t v=uint64_t(meta>>28)<<60;
                    for(int i=0;i<4;i++)v|=uint64_t(w[2+8*g+i]+256*((meta>>(7*i))&127))<<(15*i);
                    put(p+16*g+8*z,v);
                }else{
                    uint64_t v=load<uint64_t>(w+16*g+8*z);
                    uint32_t m=uint32_t(v>>60)<<28;
                    for(int i=0;i<4;i++){
                        p[2+8*g+i]=uint8_t(v>>(15*i));
                        m|=uint32_t((v>>(8+15*i))&127)<<(7*i);
                    }
                    put(p+6+8*g,m);
                }
            }else{
                int jg=26*g+z*13;
                if constexpr(!unpack){
                    auto j=p+jg;
                    uint64_t x=0,y=0;
                    for(int i=0;i<8;i++){
                        unsigned id=w[2+8*g+i]+256*((w[66+g]>>i)&1)+512*((w[74+4*g+i/2]>>(4*(i&1)))&15);
                        if(i<4)x|=uint64_t(id)<<(13*i);
                        else y|=uint64_t(id)<<(13*(i-4));
                    }
                    put(j,x|(y<<52));put(j+5,(x>>40)|(y<<12));
                    auto s=(w[106+g/2]>>(4*(g%2)))&15;
                    if(!z)p[208+g]=s;else p[208+g]|=s<<4;
                }else {
                    auto a=load<uint64_t>(w+jg),h=load<uint64_t>(w+jg+5)>>12;
                    for(int i=0;i<8;i++){
                        unsigned id=((i<4?a:h)>>(13*(i%4)))&8191;
                        p[2+8*g+i]=id;p[66+g]|=((id>>8)&1)<<i;
                        p[74+4*g+i/2]|=(id>>9)<<(4*(i&1));
                    }
                    p[106+g/2]|=((w[208+g]>>(4*z))&15)<<(4*(g%2));
                }
            }
        }
    }
}
