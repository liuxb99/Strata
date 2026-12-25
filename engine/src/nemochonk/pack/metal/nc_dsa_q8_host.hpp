// CPU oracle for Nano Q8_0 DSA cache; Metal FP16 boundary, upstream Q8 ABI.
#pragma once
#include "nc_dsa_q4_host.hpp"
namespace strata::nemochonk::metal_dsa_q8 {
using Block=std::array<uint8_t,34>;
constexpr size_t vals=32, head_dim=256, row_bytes=272;
static_assert(sizeof(Block)==34 && row_bytes==head_dim/vals*sizeof(Block));
inline bool encode_row(const float* x,uint8_t* dst,size_t cap,size_t pos){
    if(!x||!dst||pos>=cap||cap>std::numeric_limits<size_t>::max()/row_bytes)return false;
    std::array<Block,8> out{};
    for(size_t j=0;j<8;++j){
        float data[32],a=0;
        for(size_t i=0;i<32;++i){
            float v=static_cast<float>(static_cast<_Float16>(x[j*32+i]));
            if(!std::isfinite(v))return false;
            data[i]=v;a=std::max(a,std::abs(v));
        }
        const auto bits=metal_dsa_q4::half_bits(a*(1.0f/127.0f));
        const float id=a>0?127.0f/a:0.0f;
        out[j][0]=uint8_t(bits);out[j][1]=uint8_t(bits>>8);
        for(size_t i=0;i<32;++i)out[j][2+i]=uint8_t(std::clamp(metal_dsa_q4::rne(data[i]*id),-127,127));
    }
    std::memcpy(dst+pos*row_bytes,out.data(),row_bytes);return true;
}
inline bool decode_row(const uint8_t* src,float* x,size_t cap,size_t pos){
    if(!src||!x||pos>=cap||cap>std::numeric_limits<size_t>::max()/row_bytes)return false;
    for(size_t j=0;j<8;++j){
        auto* b=src+pos*row_bytes+j*34;
        const float d=metal_dsa_q4::half_value(uint16_t(b[0])|(uint16_t(b[1])<<8));
        for(size_t i=0;i<32;++i)x[j*32+i]=d*float(b[2+i]<128?int(b[2+i]):int(b[2+i])-256);
    }
    return true;
}
}
