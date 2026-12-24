// Independent opt-in MSL softmax, no official metallib changes.
// FP32 stable numerator and compensated local sums. GPU reduction is not
// identical to the host double sum; genuine per-model A/B is required.
#pragma once
inline constexpr const char* nc_pixtral_softmax_msl=R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void nc_pixtral_softmax(device float* score [[buffer(0)]],
                               device atomic_uint* fault [[buffer(1)]],
                               constant uint& n [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    // Exactly eight 32-lane simdgroups. Host verifies pipeline width.
    threadgroup float partial[8];
    threadgroup uint bad[8];
    device float* a=score+ulong(row)*n;
    float mx=-INFINITY; bool bad_input=false;
    for(uint i=tid;i<n;i+=256u) {
        float x=a[i]; bad_input|=!isfinite(x);
        mx=max(mx,isfinite(x)?x:-INFINITY);
    }
    const float sgmax=simd_max(mx);
    bool sgbad=simd_any(bad_input);
    if(lane==0) {partial[sg]=sgmax;bad[sg]=sgbad?1u:0u;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx=-INFINITY; uint badrow=0;
    for(uint i=0;i<8;++i){mx=max(mx,partial[i]);badrow|=bad[i];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(badrow) {
        if(tid==0) atomic_fetch_or_explicit(fault,1u,memory_order_relaxed);
        for(uint i=tid;i<n;i+=256u) a[i]=0.0f;
        return;
    }
    float sum=0.0f, correction=0.0f;
    for(uint i=tid;i<n;i+=256u){
        float x=exp(a[i]-mx);a[i]=x;
        float y=x-correction,t=sum+y;correction=(t-sum)-y;sum=t;
    }
    const float sgsum=simd_sum(sum);
    if(lane==0)partial[sg]=sgsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=0;
    for(uint i=0;i<8;++i)sum+=partial[i];
    if(!(sum>0)||!isfinite(sum)){
        if(tid==0)atomic_fetch_or_explicit(fault,2u,memory_order_relaxed);
        for(uint i=tid;i<n;i+=256u)a[i]=0.0f;
        return;
    }
    for(uint i=tid;i<n;i+=256u)a[i]/=sum;
}
)MSL";
