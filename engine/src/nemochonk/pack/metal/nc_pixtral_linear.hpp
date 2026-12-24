// The existing Metal engine uses MPSMatrixMultiplication with row-major matrices.
// For Pixtral, keep BF16 on disk and widen only one output-channel tile at a time;
// no new metallib/precision reduction. This header is also the host-only ABI oracle.
#pragma once
#include "nc_pixtral_source.hpp"
#include "nc_pixtral_linear_group.hpp"
#include <cstring>
#include <span>
#include <functional>
#include <chrono>

namespace strata::nemochonk {

// Per-image wall / GPU fence counters. GPU durations are counted only when timestamps exist.
struct NcPixtralTiming {
    double read_ms=0, expand_ms=0, copy_ms=0, wait_ms=0, gpu_ms=0, softmax_ms=0;
    uint64_t commands=0,gpu_timestamps=0,gpu_softmax_tiles=0,linear_tiles=0,linear_groups=0;
};
inline double pixtral_ms() {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct NcPixtralLinearPlan {
    uint32_t m=0,k=0,n=0,tile_n=0;
    uint64_t input_bytes=0,output_bytes=0,weight_tile_bytes=0,raw_tile_bytes=0,result_tile_bytes=0;
    uint64_t staging_upper_bytes=0,group_extra_bytes=0; // local host+MTL staging estimate, not device-wide measured peak
};

inline bool nc_pixtral_linear_plan(const GgufTensorInfo& t,uint32_t m,uint32_t tile_n,
                                 uint64_t caller_budget,NcPixtralLinearPlan& p,std::string& err,uint32_t group=1) {
    if ((t.gguf_type!=0&&t.gguf_type!=30) || t.dims.size()!=2 ||
         t.dims[0]<1 || t.dims[0]>8192 || t.dims[1]<1 || t.dims[1]>8192 ||
         !m || m>12100 || !tile_n || tile_n>256) {
        err="Pixtral unsupported linear geometry/type";return false;
    }
    const uint32_t k=uint32_t(t.dims[0]),n=uint32_t(t.dims[1]);tile_n=std::min(tile_n,n);
    const uint64_t bytes=t.gguf_type==0?4:2;
    if(t.nbytes!=uint64_t(k)*n*bytes){err="Pixtral linear tensor size mismatch";return false;}
    auto gp=nc_pixtral_linear_group_plan(m,k,n,tile_n,group);
    if(!gp){err="Pixtral invalid linear group";return false;}
    p={};p.group_extra_bytes=gp->extra_bytes;
    p.m=m;p.k=k;p.n=n;p.tile_n=tile_n;
    p.input_bytes=uint64_t(m)*k*4;p.output_bytes=uint64_t(m)*n*4;
    p.weight_tile_bytes=uint64_t(tile_n)*k*4;p.raw_tile_bytes=t.gguf_type==30?uint64_t(tile_n)*k*2:0;
    p.result_tile_bytes=uint64_t(m)*tile_n*4;
    // input vector held by caller + MTL input copy + full host output + reusable weight/raw/result tiles.
    // Other live vision tensors / resident LLM / MPS internal workspace must be reserved separately.
    p.staging_upper_bytes=2*p.input_bytes+p.output_bytes+p.weight_tile_bytes+p.raw_tile_bytes+p.result_tile_bytes+p.group_extra_bytes;
    if(!caller_budget || p.staging_upper_bytes>caller_budget){err="Pixtral linear staging exceeds caller budget";return false;}
    return true;
}

inline bool nc_pixtral_expand_bf16_tile(std::span<const uint8_t> raw,std::span<float> out) {
    if(raw.size()%2 || raw.size()/2!=out.size()) return false;
    for(size_t i=0;i<out.size();++i) {
        const uint16_t u=uint16_t(raw[2*i]) | (uint16_t(raw[2*i+1])<<8);
        out[i]=nc_dq::bf16_to_f32(u);
    }
    return true;
}

} // namespace strata::nemochonk

#ifdef __OBJC__
#import <Metal/Metal.h>
namespace strata::nemochonk {
// Experimental native MPS primitive. Caller supplies device, queue, explicit bounded staging budget.
// A validated source header is mandatory; no device creation/serve/CLI or auto-routing here.
bool nc_pixtral_mps_linear(const NcPixtralSource& source,const std::string& name,
                          id<MTLDevice> dev,id<MTLCommandQueue> queue,
                          std::span<const float> input,uint32_t rows,uint32_t tile_rows,
                          uint64_t staging_budget,std::vector<float>& output,std::string& err,
                          const std::function<bool()>& stopped={},NcPixtralTiming* timings=nullptr,uint32_t group=1);
}
#endif
