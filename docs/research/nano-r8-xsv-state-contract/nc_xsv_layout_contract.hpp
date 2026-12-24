#pragma once
#include "nc_xsv_state_contract.hpp"
namespace xsvstate {
// Byte offsets for batch row-only B buffers. All per-slot state remains at
// that slot's own buffer base (GDP layer offset, history local t, KV pos).
struct SegmentOffsets {
    uint64_t proj,u,q,k,v,ik,qi,wi,att,hrows,logits;
};
inline std::optional<SegmentOffsets> offsets(uint32_t R,uint32_t row0,uint32_t n){
    if(!R||R>8||!n||n>4||row0>R||n>R-row0)return {};
    const uint64_t r=row0,t=R;
    return SegmentOffsets{r*18528*4,r*1536*4,r*4096*4,
        (t*4096+r*256)*4,(t*(4096+256)+r*256)*4,(t*(4096+512)+r*128)*4,
        r*512*4,(t*512+r*4)*4,r*4096*4,r*3072*4,r*262144*4};
}
struct MtpPlan {uint32_t lo,len,split;};
inline std::optional<MtpPlan> mtp_plan(uint32_t pos,uint32_t T,uint32_t old_lo,uint32_t W,uint32_t ctx){
    if(!T||T>4||!W||(W&(W-1))||W>ctx||pos>ctx||T>ctx-pos||old_lo>pos)return {};
    const uint32_t end=pos+T,lo=std::max(old_lo,end>W?end-W:0u),len=std::max(1u,std::min(W,end-lo));
    return MtpPlan{lo,len,len<=128?1u:std::min(32u,(len+63)/64)};
}
} // namespace xsvstate
