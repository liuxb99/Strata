// Synthetic Metal fixture proposal, uncompiled/untested. No engine code.
#include <metal_stdlib>
using namespace metal;
struct Args {uint x,y,z;};
struct Params {uint T,U,rows,R,shared,error;};
kernel void fixture_prepare(device uint* meta [[buffer(0)]],device Args* args [[buffer(1)]],
   constant Params& p [[buffer(2)]],uint tid [[thread_position_in_grid]]){
    if(tid!=0)return;
    const bool ok=p.T>=1&&p.T<=8&&p.U>=1&&p.U<=p.T*10&&p.error==0&&
       ((p.rows==4096&&p.R==4&&p.shared<=4096)||(p.rows==768&&p.R==2&&p.shared<=3072));
    meta[0]=ok?p.U:0;meta[1]=ok?0:1;
    // Error: nonzero inert indirect grid; no zero-grid assumption.
    args[0]={ok?p.U*(p.rows/(4*p.R))+(p.shared+7)/8:1,1,1};
}
kernel void fixture_write(device const uint* meta [[buffer(0)]],
   device atomic_uint* routed [[buffer(1)]],device atomic_uint* shared [[buffer(2)]],
   constant Params& p [[buffer(3)]],constant uint& indirect [[buffer(4)]],
   uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
   uint lane [[thread_index_in_simdgroup]]){
    if(meta[1]||lane!=0)return;
    uint per=p.rows/(4*p.R),U=meta[0];
    uint boundary=(indirect?U:p.T*10)*per;
    if(tg>=boundary){
        uint row=((tg-boundary)*4+sg)*2;
        for(uint j=0;j<2&&row+j<p.shared;j++)atomic_fetch_add_explicit(shared+row+j,0x10000001u+2u*(row+j),memory_order_relaxed);
        return;
    }
    uint g=tg/per;if(g>=U)return;
    uint row=((tg%per)*4+sg)*p.R;
    for(uint j=0;j<p.R;j++)atomic_fetch_add_explicit(routed+g*p.rows+row+j,0x20000001u+2u*(g*p.rows+row+j),memory_order_relaxed);
}
