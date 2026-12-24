// Independently reject unwritten active words, even if both A/B arms agree.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
namespace nc_k2_test {
inline bool written_finite_nonzero(const uint8_t* active, size_t bytes) {
    if(!active || !bytes || bytes%4) return false;
    bool nonzero=false;
    for(size_t i=0;i<bytes;i+=4){
        uint32_t bits=0;float f=0;
        memcpy(&bits,active+i,4);memcpy(&f,&bits,4);
        if(bits==0xA7A7A7A7u || !std::isfinite(f)) return false;
        nonzero|=f!=0;
    }
    return nonzero;
}
inline bool exact_active_pair(const uint8_t* a,const uint8_t* b,size_t bytes) {
    return written_finite_nonzero(a,bytes)&&written_finite_nonzero(b,bytes)&&memcmp(a,b,bytes)==0;
}
}
