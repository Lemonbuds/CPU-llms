#pragma once
// One CPU library / serial sequence. Change the table only between synchronous
// graphs. The hook owner additionally checks the DFlash phase before omit().
#include <atomic>
#include <array>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <cstddef>
namespace nextvocab {
constexpr int words=202048, group=16, first_special=200000;
static std::array<uint8_t,words/group> keep{};
static bool active=false;
static int retained=0;
static std::atomic<uint64_t> skipped{0};
inline bool omit(int kind,int n,float* out,size_t pitch,int64_t r0,int64_t r1,int64_t c0,int64_t c1) {
    // Only the UD IQ3_S shared head of this checkpoint. Skip complete excluded
    // groups. Unknown layouts, shortened edge strips and other phases fall back.
    if(!active || kind!=21 || n!=6656 || !out || pitch!=words || r0<0 || r1>words ||
       r0>=r1 || r0%group || r1%group || c0<0 || c0>=c1 || c1>16) return false;
    for(int64_t g=r0/group;g<r1/group;++g) if(keep[g]) return false;
    for(int64_t c=c0;c<c1;++c)
        std::fill(out+c*pitch+r0,out+c*pitch+r1,-std::numeric_limits<float>::infinity());
    skipped.fetch_add(uint64_t(r1-r0)*uint64_t(c1-c0),std::memory_order_relaxed);
    return true;
}
}
#if defined(__GNUC__)
#define NEXT_EXPORT __attribute__((visibility("default"),used))
#else
#define NEXT_EXPORT
#endif
extern "C" NEXT_EXPORT int next_vocab(const int32_t* ids,int count,int floor_tokens) {
    using namespace nextvocab;
    active=false;
    skipped.store(0,std::memory_order_relaxed);
    if(floor_tokens==0) return words;
    if(!ids || count<0 || floor_tokens<group || floor_tokens>words || floor_tokens%group) return -1;
    keep.fill(0);
    std::fill_n(keep.begin(),floor_tokens/group,uint8_t(1));
    std::fill(keep.begin()+first_special/group,keep.end(),uint8_t(1));
    for(int i=0;i<count;++i) {
        if(ids[i]<0 || ids[i]>=words) return -1;
        keep[ids[i]/group]=1;
    }
    active=true;
    retained=int(std::count(keep.begin(),keep.end(),uint8_t(1)))*group;
    return retained;
}
extern "C" NEXT_EXPORT int next_vocab_append(const int32_t* ids,int count) {
    using namespace nextvocab;
    skipped.store(0,std::memory_order_relaxed);
    if(!active || !ids || count<0){active=false;return -1;}
    for(int i=0;i<count;++i) {
        if(ids[i]<0 || ids[i]>=words){active=false;return -1;}
        auto &bit=keep[ids[i]/group];
        if(!bit){bit=1;retained+=group;}
    }
    return retained;
}
extern "C" NEXT_EXPORT uint64_t next_vocab_skipped() {
    return nextvocab::skipped.load(std::memory_order_relaxed);
}
#undef NEXT_EXPORT
