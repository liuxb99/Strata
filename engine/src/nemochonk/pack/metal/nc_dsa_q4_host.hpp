// Experimental host reference for the native NemoChonk Q4_0 DSA cache.
// Format follows upstream c09449a6a (nc_kernels.cu k_kv_cache_append_q4_0).
// No production dispatch: this is a CPU ABI and numerical oracle only.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::nemochonk::metal_dsa_q4 {
using Block = std::array<uint8_t,18>;
constexpr size_t vals = 32;
constexpr size_t head_dim = 256;
constexpr size_t row_bytes = head_dim / vals * sizeof(Block);
static_assert(sizeof(Block)==18 && row_bytes==144);
inline bool range(size_t pos,size_t count,size_t cap) {
    return pos <= cap && count <= cap-pos && cap <= std::numeric_limits<size_t>::max()/row_bytes;
}
// Native Apple Clang half provides IEEE RN scale bits. The wire format is little-endian.
inline uint16_t half_bits(float v) {
    _Float16 h=static_cast<_Float16>(v);
    uint16_t u=0; static_assert(sizeof(h)==sizeof(u)); std::memcpy(&u,&h,sizeof(u)); return u;
}
inline float half_value(uint16_t u) {
    _Float16 h; std::memcpy(&h,&u,sizeof(h)); return static_cast<float>(h);
}
// Explicit nearest-even, independent of process floating point rounding mode.
inline int rne(float x) {
    const float f=std::floor(x), frac=x-f;
    int n=static_cast<int>(f);
    return frac>0.5f || (frac==0.5f && (n&1)) ? n+1 : n;
}
inline bool encode(const float* x, Block& output) {
    if(!x) return false;
    float m=0;
    for(size_t i=0;i<vals;++i) {
        if(!std::isfinite(x[i])) return false;
        if(std::abs(x[i])>std::abs(m) || (std::abs(x[i])==std::abs(m) && x[i]>m)) m=x[i];
    }
    const float d=m*(-0.125f);
    const auto bits=half_bits(d);
    if(!std::isfinite(half_value(bits))) return false;
    const float id=d!=0?1.0f/d:0.0f;
    if(!std::isfinite(id)) return false;
    Block b{}; b[0]=uint8_t(bits); b[1]=uint8_t(bits>>8);
    auto q=[&](size_t i){return unsigned(std::clamp(rne(x[i]*id+8.0f),0,15));};
    for(size_t i=0;i<16;++i) b[2+i]=uint8_t(q(i)|(q(i+16)<<4));
    output=b; return true;
}
inline void decode(const Block& b,float* out) {
    const float d=half_value(uint16_t(b[0])|(uint16_t(b[1])<<8));
    for(size_t i=0;i<16;++i) {
        out[i]=d*(int(b[2+i]&15)-8);
        out[i+16]=d*(int(b[2+i]>>4)-8);
    }
}
inline bool encode_row(const float* x,uint8_t* dst,size_t cap,size_t pos) {
    if(!dst||!x||!range(pos,1,cap)) return false;
    std::array<Block,head_dim/vals> temp{};
    for(size_t i=0;i<temp.size();++i) if(!encode(x+i*vals,temp[i])) return false;
    std::memcpy(dst+pos*row_bytes,temp.data(),row_bytes); return true;
}
inline bool decode_row(const uint8_t* src,float* x,size_t cap,size_t pos) {
    if(!src||!x||!range(pos,1,cap)) return false;
    for(size_t i=0;i<head_dim/vals;++i){
        Block b; std::memcpy(b.data(),src+pos*row_bytes+i*sizeof(Block),sizeof(Block));
        decode(b,x+i*vals);
    }
    return true;
}
}
