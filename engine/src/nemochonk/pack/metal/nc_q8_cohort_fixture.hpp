// Standalone pure-projection fixture; no production dispatch or KV changes.
#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>
#include "nc_slot_row_abi.hpp"
namespace ncq8fixture {
struct GemvP { uint32_t rows,K,ldx,ldy,M,acc,code,pad; };
static_assert(sizeof(GemvP)==32);
constexpr uint32_t Q8=40, ROWS=1024, K=3072, MAX_ROWS=4;
constexpr size_t GUARD=64;
constexpr uint32_t CANARY=0x7fa1b2c3;
struct Sizes { uint64_t w,x,y; };
inline std::optional<Sizes> sizes(GemvP p) {
    if(!p.rows || p.rows%2 || !p.K || p.K%256 || !p.M || p.M>MAX_ROWS ||
       p.ldx<p.K || p.ldy<p.rows || p.ldx%4 || p.code!=Q8 || p.acc || p.pad) return {};
    Sizes s{}; uint64_t n;
    if(!ncslot::mul(p.rows,p.K/32,n)||!ncslot::mul(n,34,s.w)||
       !ncslot::mul(p.M,p.ldx,n)||!ncslot::mul(n,4,s.x)||
       !ncslot::mul(p.M,p.ldy,n)||!ncslot::mul(n,4,s.y)) return {};
    return s;
}
inline bool spans(GemvP p,uint64_t wb,uint64_t xb,uint64_t yb) {
    const auto s=sizes(p); return s&&s->w<=wb&&s->x<=xb&&s->y<=yb;
}
inline bool unique_rows(std::span<const unsigned> order) {
    if(order.empty()||order.size()>MAX_ROWS)return false;
    unsigned mask=0;
    for(auto i:order){if(i>=MAX_ROWS||(mask&(1u<<i)))return false;mask|=1u<<i;}
    return true;
}
// Q8_0 bytes: 2-byte little-endian FP16 scale (1/32 = 0x2800), 32 signed bytes.
inline std::vector<uint8_t> weights(unsigned rows=ROWS,unsigned k=K) {
    std::vector<uint8_t> w(size_t(rows)*(k/32)*34);
    for(unsigned r=0;r<rows;++r)for(unsigned b=0;b<k/32;++b){
        const size_t off=(size_t(r)*(k/32)+b)*34;
        w[off]=0;w[off+1]=0x28;
        for(unsigned j=0;j<32;++j)w[off+2+j]=uint8_t(int((r*17+j*5+b*13+(r*b)%11)%15)-7);
    }
    return w;
}
inline std::vector<float> input(unsigned slot,unsigned k=K) {
    std::vector<float> x(k);
    for(unsigned i=0;i<k;++i)x[i]=slot==3?0.0f:float(int((i*(slot+3)+(i/13)*(slot+5)+slot*7)%17)-8)/16.0f;
    return x;
}
inline float oracle(std::span<const uint8_t> w,std::span<const float> x,unsigned row,unsigned k=K) {
    // All sums are exact dyadic values for this fixture; the maximum integer
    // numerator is bounded by K*7*8, comfortably below binary32 precision.
    int64_t n=0;
    for(unsigned b=0;b<k/32;++b)for(unsigned j=0;j<32;++j){
        const auto u=w[(size_t(row)*(k/32)+b)*34+2+j];
        n+=(u<128?int(u):int(u)-256)*int(x[b*32+j]*16.0f);
    }
    return float(n)/512.0f;
}
inline uint32_t bits(float f){return std::bit_cast<uint32_t>(f);}
inline unsigned argmax(std::span<const float> y){unsigned r=0;for(unsigned i=1;i<y.size();++i)if(y[i]>y[r])r=i;return r;}
}
