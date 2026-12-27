// Explicit isolated ABI test. No model, no service, no production metallib edits.
// Default invocation never creates a Metal device; --execute-authorized required.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "muse_prefill_a8_contract.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
using namespace strata::glimmer::research;
static constexpr char shader[] = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct Args { uint T,N,K; };
// 16 packed weight rows x32 activation rows. Each group32 is two K16
// integer tensor operations. Only threadgroup tile is expanded; no global
// unpacked weight matrix or modified original weights.
kernel void packed_q8_a8(device const uchar* W [[buffer(0)]],
                          device const int8_t* X [[buffer(1)]],
                          device const float* S [[buffer(2)]],
                          device float* Y [[buffer(3)]],
                          constant Args& a [[buffer(4)]],
                          uint2 tile [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr auto d0=matmul2d_descriptor(16,32,16,false,true,false,matmul2d_descriptor::mode::multiply);
    constexpr auto d1=matmul2d_descriptor(16,32,16,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0,execution_simdgroup> first;
    using Next=matmul2d<d1,execution_simdgroup>;
    Next next;
    auto A=next.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    auto B=next.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    // SDK 27 MSL4.1 decltype(local) includes the thread address qualifier,
    // which does not match the public get_destination operand trait. Explicit
    // SDK-provided operand type aliases are unqualified.
    using AType=Next::cooperative_tensor_left_input_t<int8_t,int8_t,int32_t>;
    using BType=Next::cooperative_tensor_right_input_t<int8_t,int8_t,int32_t>;
    auto C=next.get_destination_cooperative_tensor<AType,BType,int32_t>();
    threadgroup int8_t wtile[16*16],xtile[32*16];
    threadgroup int itile[16*32];
    auto wt=tensor(wtile,extents<int,16,16>());
    auto xt=tensor(xtile,extents<int,16,32>());
    auto it=tensor(itile,extents<int,32,16>());
    float sums[16];
    for(uint j=0;j<16;j++)sums[j]=0;
    const uint groups=a.K/32,wb=tile.x*16,tb=tile.y*32;
    for(uint g=0;g<groups;g++){
      for(uint h=0;h<2;h++){
        for(uint j=lane;j<16*16;j+=32){
          uint n=wb+j/16,k=j%16;
          wtile[j]=n<a.N?as_type<int8_t>(W[(n*groups+g)*34+2+h*16+k]):int8_t(0);
        }
        for(uint j=lane;j<32*16;j+=32){
          uint t=tb+j/16,k=j%16;
          xtile[j]=t<a.T?X[t*a.K+g*32+h*16+k]:int8_t(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        A.load(wt);B.load(xt);
        if(h==0)first.run(A,B,C);else next.run(A,B,C);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      C.store(it);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for(uint j=0;j<16;j++){
        uint q=lane+32*j,n=wb+q/32,t=tb+q%32;
        if(n<a.N && t<a.T){
          device const uchar* p=W+(n*groups+g)*34;
          ushort u=ushort(p[0])|(ushort(p[1])<<8);
          sums[j]+=float(as_type<half>(u))*S[t*groups+g]*float(itile[q]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint j=0;j<16;j++){
      uint q=lane+32*j,n=wb+q/32,t=tb+q%32;
      if(n<a.N && t<a.T)Y[t*a.N+n]=sums[j];
    }
}
)MSL";
struct Args { uint32_t T,N,K; };
int main(int argc,char**argv){
  if(argc!=2||std::strcmp(argv[1],"--execute-authorized")){
    std::puts("NO_GPU_RUN: explicit isolated execution required");return 0;
  }
  @autoreleasepool {
    constexpr uint32_t T=130,N=17,K=256,G=K/32;
    std::mt19937 rng(71);std::uniform_real_distribution<float> f(-3,3);
    std::vector<uint8_t>w(N*G*34);for(auto&v:w)v=uint8_t(rng());
    for(size_t i=0;i<w.size();i+=34){w[i]=0;w[i+1]=0x30;}
    std::vector<float>x(T*K);for(auto&v:x)v=f(rng);
    std::vector<int8_t> codes;std::vector<float> scales;std::vector<double> truth;
    for(unsigned t=0;t<T;t++) {
      auto a=stage_a(std::span(x).subspan(t*K,K));
      codes.insert(codes.end(),a.code.begin(),a.code.end());
      for(double&v:a.scale){v=float(v);scales.push_back(float(v));}
      for(unsigned n=0;n<N;n++)truth.push_back(dot_a8(8,std::span(w).subspan(n*G*34,G*34),a));
    }
    id<MTLDevice>dev=MTLCreateSystemDefaultDevice(); if(!dev){std::puts("NO_DEVICE");return 2;}
    NSError* error=nil;
    MTLCompileOptions* opt=[MTLCompileOptions new];
    opt.mathMode=MTLMathModeSafe;
    opt.languageVersion=MTLLanguageVersion4_1;
    NSString* src=[[NSString alloc] initWithUTF8String:shader];
    id<MTLLibrary> lib=[dev newLibraryWithSource:src options:opt error:&error];
    if(!lib){std::fprintf(stderr,"MSL_COMPILE_FAIL: %s\n", error.localizedDescription.UTF8String);return 3;}
    id<MTLFunction> fn=[lib newFunctionWithName:@"packed_q8_a8"];if(!fn)return 4;
    id<MTLComputePipelineState> pipeline=[dev newComputePipelineStateWithFunction:fn error:&error];if(!pipeline)return 5;
    id<MTLBuffer> wb=[dev newBufferWithBytes:w.data() length:w.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> xb=[dev newBufferWithBytes:codes.data() length:codes.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb=[dev newBufferWithBytes:scales.data() length:scales.size()*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb=[dev newBufferWithLength:T*N*sizeof(float) options:MTLResourceStorageModeShared];
    if(!wb||!xb||!sb||!yb)return 6;
    id<MTLCommandQueue>q=[dev newCommandQueue];id<MTLCommandBuffer>cb=[q commandBuffer];id<MTLComputeCommandEncoder>enc=[cb computeCommandEncoder];
    if(!q||!cb||!enc)return 7;
    Args a{T,N,K};[enc setComputePipelineState:pipeline];[enc setBuffer:wb offset:0 atIndex:0];[enc setBuffer:xb offset:0 atIndex:1];[enc setBuffer:sb offset:0 atIndex:2];[enc setBuffer:yb offset:0 atIndex:3];[enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N+15)/16,(T+31)/32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)return 8;
    auto*actual=static_cast<const float*>(yb.contents);double maxerr=0;
    for(size_t i=0;i<truth.size();i++){
      double err=std::abs(double(actual[i])-truth[i]);if(!std::isfinite(actual[i])||err>1e-3+2e-6*std::abs(truth[i])){std::fprintf(stderr,"GPU_DIFF_FAIL index=%zu err=%g\n",i,err);return 9;}
      maxerr=std::max(maxerr,err);
    }
    if(std::memcmp(w.data(),wb.contents,w.size()))return 10;
    std::printf("Runtime MPP packed Q8/A8 INT8xINT8->INT32 tensor ABI PASS %zu outputs maxabs=%g; no throughput claim\n",truth.size(),maxerr);
  }
}
