// Same-size Arm backend, included in namespace nextlayout.
struct alignas(128) Table3 {
    uint32_t q[8192];
    Table3(){
        for(int i=0;i<8192;i++){
            int v[4]={};
            for(int j=0;j<4;j++)v[j]=((iq3s_grid[i&511]>>(j*8))&255)*((i>>(9+j))&1?-1:1);
            q[i]=uint32_t(uint8_t(v[0]))|(uint32_t(uint8_t(v[1]))<<8)|(uint32_t(uint8_t(v[2]))<<16)|(uint32_t(uint8_t(v[3]))<<24);
        }
    }
};
template<int K> inline Group read_tuples(const uint8_t *p,int g,int32x4_t &sc){
    Group z;
    if constexpr(K==16){
        auto x=load<uint64_t>(p+16*g),y=load<uint64_t>(p+16*g+8);
        sc=paired::scales(x>>60,y>>60);
        #pragma clang loop unroll(full)
        for(int i=0;i<4;i++){
            auto t=paired::data<256>.p;
            auto a=t[(x>>(15*i))&32767],b=t[(y>>(15*i))&32767];
            z.q[i]=vreinterpretq_s8_u64(uint64x2_t{a,b});
        }
    }else{
        static const Table3 table;
        sc=paired::scales(p[208+g]&15,p[208+g]>>4);
        auto j=p+26*g;
        #pragma clang loop unroll(full)
        for(int l=0;l<2;l++){
            auto a=load<uint64_t>(j+5*l)>>(12*l),b=load<uint64_t>(j+5*l+13)>>(12*l);
            #pragma clang loop unroll(full)
            for(int i=0;i<2;i++){
                auto pair=[&](uint64_t v){return table.q[(v>>(26*i))&8191]|(uint64_t(table.q[(v>>(26*i+13))&8191])<<32);};
                z.q[2*l+i]=vreinterpretq_s8_u64(uint64x2_t{pair(a),pair(b)});
            }
        }
    }
    return z;
}
