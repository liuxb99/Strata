// K2 research contract. Pure host bounds checker; no allocation or service API.
#pragma once
#include <cstdint>
namespace nc_k2 {
inline bool span(uint64_t length, uint64_t off, uint64_t n) {
    return off <= length && n <= length - off;
}
struct Plan {
    uint64_t shoff=0, shared_weight=0, route_input=0, route_output=0, shared_input=0, shared_output=0;
    uint32_t route_tg=0, shared_tg=0;
};
inline bool plan(uint32_t t,uint32_t st,uint32_t rows,uint32_t cols,Plan& p) {
    if(t<1 || t>8 || st<1 || st>2 || rows!=(st==1?4096u:3072u) || cols!=(st==1?3072u:4096u))return false;
    p.shoff=uint64_t(t)*10*4096*4;
    p.shared_weight=uint64_t(rows)*cols/32*34;
    p.route_input=uint64_t(t)*(st==1?768:10*4096)*4;
    p.route_output=uint64_t(t)*10*(st==1?4096:768)*4;
    p.shared_input=uint64_t(t)*cols*4;
    p.shared_output=uint64_t(t)*rows*4;
    p.route_tg=t*10*(st==1?256:96);
    p.shared_tg=(rows+7)/8;
    return true;
}
}
