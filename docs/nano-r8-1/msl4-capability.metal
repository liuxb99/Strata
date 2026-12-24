#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
// Compile-only capability probe: never dispatch this synthetic kernel.
kernel void r8_msl4_capability(device uint* out [[buffer(0)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BK = 64, BM = 32, RB = 64, AST = BK+8;
    threadgroup half smem[(BM+RB)*AST];
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + BM*AST;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(BM,RB,BK,false,true,false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc,execution_simdgroups<4>> op;
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tA(As,dextents<int32_t,2>(BK,BM),array<int32_t,2>{1,AST});
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tB(Bs,dextents<int32_t,2>(BK,RB),array<int32_t,2>{1,AST});
    auto cT=op.template get_destination_cooperative_tensor<decltype(tA),decltype(tB),float>();
    if(tid==0u)out[0]=uint(cT.get_capacity());
}
