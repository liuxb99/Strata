// Experimental MPS-native Pixtral full-forward interface, opt-in by caller.
#pragma once
#include "nc_pixtral_linear.hpp"
#include "nc_pixtral_tile_group.hpp"
#include <functional>

namespace strata::nemochonk {
struct NcPixtralForwardPlan {
    uint64_t decoded_rgb=0, live_host_upper=0, linear_stage=0, attention_stage=0, required=0;
    uint64_t group_extra_output=0, group_extra_workspace_reserve=0;
};
inline bool nc_pixtral_forward_plan(const NcPixtralGeometry& g,int w,int h,uint64_t budget,
                                   NcPixtralForwardPlan& p,std::string& err,uint32_t group=1) {
    if(!g.patch_count||g.patch_count>12100||!g.merged_count||g.merged_count>3025||w<=0||h<=0||
       uint64_t(w)*uint64_t(h)>64000000){err="Pixtral invalid forward geometry";return false;}
    const uint64_t N=g.patch_count,M=g.merged_count;
    const auto group_plan=nc_pixtral_tile_group_plan(g.patch_count,group);
    if(!group_plan){err="Pixtral invalid attention group";return false;}
    p={};
    p.decoded_rgb=uint64_t(w)*h*3;
    // Conservative simultaneous live host buffers: CHW, flattened patches, residual/normalized/
    // QKV/attention/projection, MLP gate/up/product/output, RoPE, merger, projected image rows.
    p.live_host_upper=4*p.decoded_rgb+4*(3ull*g.width*g.height+N*(588+9*2048+3*6144+256)+
                      M*(8192+2048+2*3072)+uint64_t(g.image_embeddings)*3072);
    // MPS raw/F32 128-channel weight tile, input copy, candidate output and output tile.
    p.linear_stage=4*(2*N*6144+N*6144+128*8192+N*128)+2*128*8192;
    // one head's q/k/v and 128-query score/output tile; shared host/Metal staging.
    p.attention_stage=4*(3*N*128+2*128*N+4*128*128);
    p.group_extra_output=group_plan->extra_output_bytes;
    p.group_extra_workspace_reserve=group_plan->extra_workspace_reserve;
    p.required=p.live_host_upper+std::max(p.linear_stage,p.attention_stage)+(64ull<<20)
        +p.group_extra_output+p.group_extra_workspace_reserve;
    p.attention_stage+=p.group_extra_output;
    // 64 MiB extra is not measured MPS workspace; caller separately reserves actual device/OS safety.
    if(!budget||p.required>budget){err="Pixtral forward staging exceeds explicit budget";return false;}
    return true;
}
}

#ifdef __OBJC__
namespace strata::nemochonk {
bool nc_pixtral_probe_file(const std::string& image,int& w,int& h,NcPixtralGeometry& g,std::string& err);
bool nc_pixtral_mps_encode_file(const NcPixtralSource& source,const std::string& image,
    id<MTLDevice> dev,id<MTLCommandQueue> queue,uint64_t budget,std::vector<uint16_t>& embeds,
    NcPixtralGeometry& geometry,std::string& err,const std::function<bool()>& stopped={},const std::function<void(const char*,double)>& progress={});
}
#endif
