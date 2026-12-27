// Isolated synthetic realistic-size M5 Q8_0/A8 vs exact stock FP16+MPS stage.
// No actual model files; explicit safe execution only. Weights are original
// fixture-format packed Q8_0, shared by both arms.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "muse_prefill_a8_contract.hpp"
#include "glimmer_metal_ctx.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <array>
using namespace strata::glimmer;
using namespace strata::glimmer::research;
using namespace strata::glimmer::metal;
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
    auto C1=next.get_destination_cooperative_tensor<AType,BType,int32_t>();
    // Register-resident cooperative fragments, two weight fragments share B.
    // Public MPP logical coordinates (K-fast input, token-fast destination)
    // avoid SDK-private MLX lane layout assumptions. Preserve two original
    // Q8_0 group32 K16 steps, original per-group weight/activation scales.
    float sums0[16],sums1[16];
    #pragma unroll full
    for(uint j=0;j<16;j++){sums0[j]=0;sums1[j]=0;}
    const uint groups=a.K/32,wb=tile.x*32,tb=tile.y*32;
    for(uint g=0;g<groups;g++){
      #pragma unroll full
      for(uint h=0;h<2;h++){
        #pragma unroll full
        for(ushort j=0;j<B.get_capacity();j++)if(B.get_mask(j)){
          auto id=B.get_multidimensional_index(j);
          uint k=id[0],t=tb+id[1];
          B[j]=t<a.T?X[t*a.K+g*32+h*16+k]:int8_t(0);
        }
        #pragma unroll full
        for(uint frag=0;frag<2;frag++){
          #pragma unroll full
          for(ushort j=0;j<A.get_capacity();j++)if(A.get_mask(j)){
            auto id=A.get_multidimensional_index(j);
            uint k=id[0],n=wb+frag*16+id[1];
            A[j]=n<a.N?as_type<int8_t>(W[(n*groups+g)*34+2+h*16+k]):int8_t(0);
          }
          if(frag==0){if(h==0)first.run(A,B,C);else next.run(A,B,C);}
          else{if(h==0)first.run(A,B,C1);else next.run(A,B,C1);}
        }
      }
      #pragma unroll full
      for(ushort j=0;j<C.get_capacity();j++)if(C.get_mask(j)){
        auto id=C.get_multidimensional_index(j);
        uint t=tb+id[0],n=wb+id[1];
        if(n<a.N && t<a.T){
          device const uchar* p=W+(n*groups+g)*34;
          ushort u=ushort(p[0])|(ushort(p[1])<<8);
          sums0[j]+=float(as_type<half>(u))*S[t*groups+g]*float(C[j]);
        }
        n+=16;
        if(n<a.N && t<a.T){
          device const uchar* p=W+(n*groups+g)*34;
          ushort u=ushort(p[0])|(ushort(p[1])<<8);
          sums1[j]+=float(as_type<half>(u))*S[t*groups+g]*float(C1[j]);
        }
      }
    }
    #pragma unroll full
    for(ushort j=0;j<C.get_capacity();j++)if(C.get_mask(j)){
      auto id=C.get_multidimensional_index(j);
      uint t=tb+id[0],n=wb+id[1];
      if(n<a.N && t<a.T)Y[t*a.N+n]=sums0[j];
      n+=16;
      if(n<a.N && t<a.T)Y[t*a.N+n]=sums1[j];
    }
}

kernel void stage_a8(device const float* X [[buffer(0)]],
                     device int8_t* Q [[buffer(1)]],
                     device float* S [[buffer(2)]],
                     constant uint& groups [[buffer(3)]],
                     uint g [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    if(g>=groups)return;
    float v=X[g*32+lane], mx=simd_max(abs(v));
    float scale=mx/127.0f;
    if(lane==0)S[g]=scale;
    Q[g*32+lane]=scale>0?int8_t(clamp(round(v/scale),-127.0f,127.0f)):int8_t(0);
}
)MSL";
struct Args{uint32_t T,N,K;};
struct F32ToF16Args{uint32_t n_in,n_tok,n_tok_pad,x_stride;};
struct DeqF16Args{uint32_t n_in,n_rows,row_offset,row_bytes;float scale;uint32_t pad;};
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
struct Timing{double wall,gpu;};
int main(int argc,char**argv){
  if(argc!=5||std::strcmp(argv[1],"--execute-authorized")){
    std::puts("NO_GPU_RUN: explicit isolated execution required");return 0;
  }
  uint32_t K=uint32_t(std::strtoul(argv[2],nullptr,10)),N=uint32_t(std::strtoul(argv[3],nullptr,10)),T=uint32_t(std::strtoul(argv[4],nullptr,10));
  if(!((K==6656&&N==4096)||(K==19968&&N==6656)) || !(T==128||T==256||T==512)){
    std::puts("UNSUPPORTED_SHAPE");return 2;
  }
  @autoreleasepool {try {
    MetalCtx ctx;
    if(ctx.caps().apple_family<10)return 3;
    uint32_t G=K/32,RB=G*34,totalGroups=T*G;
    // Cap allocations; only one synthetic projection per run.
    auto w=ctx.alloc_shared(size_t(N)*RB),x=ctx.alloc_shared(size_t(T)*K*sizeof(float));
    auto xa=ctx.alloc_shared(size_t(T)*K),sa=ctx.alloc_shared(size_t(T)*G*sizeof(float));
    auto xf=ctx.alloc_shared(size_t(T)*K*2),wf=ctx.alloc_shared(size_t(N)*K*2);
    auto ys=ctx.alloc_shared(size_t(T)*N*sizeof(float)),ya=ctx.alloc_shared(size_t(T)*N*sizeof(float));
    auto* wp=static_cast<uint8_t*>(w.cpu_ptr);auto* xp=static_cast<float*>(x.cpu_ptr);
    std::mt19937 rng(732);std::uniform_real_distribution<float> dis(-1,1);
    // Realistic signed code variance and small scales; no model or weights read.
    for(size_t b=0;b<size_t(N)*G;b++){
      wp[b*34]=uint8_t(rng());wp[b*34+1]=0x20; // finite positive fp16
      for(int j=0;j<32;j++) wp[b*34+2+j]=uint8_t(rng());
    }
    for(size_t i=0;i<size_t(T)*K;i++)xp[i]=dis(rng);
    uint64_t witness=1469598103934665603ULL;
    for(size_t i=0;i<size_t(N)*RB;i++)witness=(witness^wp[i])*1099511628211ULL;
    NSError*error=nil;MTLCompileOptions* opt=[MTLCompileOptions new];opt.mathMode=MTLMathModeSafe;
    opt.languageVersion=MTLLanguageVersion4_1;
    auto lib=[ctx.device() newLibraryWithSource:[[NSString alloc]initWithUTF8String:shader] options:opt error:&error];
    if(!lib){std::fprintf(stderr,"MSL_COMPILE_FAIL %s\n",error.localizedDescription.UTF8String);return 4;}
    auto aq=[ctx.device() newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stage_a8"] error:&error];
    auto tm=[ctx.device() newComputePipelineStateWithFunction:[lib newFunctionWithName:@"packed_q8_a8"] error:&error];
    if(!aq||!tm)return 5;
    auto fx=MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"));
    auto dw=MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_to_f16",8));
    auto dx=[MPSMatrixDescriptor matrixDescriptorWithRows:T columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16];
    auto mdw=[MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K*2 dataType:MPSDataTypeFloat16];
    auto dy=[MPSMatrixDescriptor matrixDescriptorWithRows:T columns:N rowBytes:N*4 dataType:MPSDataTypeFloat32];
    auto mx=[[MPSMatrix alloc]initWithBuffer:MetalCtx::as_buf(xf) descriptor:dx];
    auto mw=[[MPSMatrix alloc]initWithBuffer:MetalCtx::as_buf(wf) descriptor:mdw];
    auto my=[[MPSMatrix alloc]initWithBuffer:MetalCtx::as_buf(ys) descriptor:dy];
    auto mm=[[MPSMatrixMultiplication alloc]initWithDevice:ctx.device() transposeLeft:NO transposeRight:YES resultRows:T resultColumns:N interiorColumns:K alpha:1 beta:0];
    auto run=[&](bool a8)->Timing{
      auto start=Clock::now();ctx.begin_cmd();auto cb=ctx.command_buffer();auto enc=ctx.encoder();
      if(a8){
        [enc setComputePipelineState:aq];[enc setBuffer:MetalCtx::as_buf(x) offset:0 atIndex:0];[enc setBuffer:MetalCtx::as_buf(xa) offset:0 atIndex:1];[enc setBuffer:MetalCtx::as_buf(sa) offset:0 atIndex:2];[enc setBytes:&totalGroups length:sizeof(totalGroups) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(totalGroups,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        // Explicit command memory dependency (existing ctx same compute encoder).
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        Args args{T,N,K};
        [enc setComputePipelineState:tm];[enc setBuffer:MetalCtx::as_buf(w) offset:0 atIndex:0];[enc setBuffer:MetalCtx::as_buf(xa) offset:0 atIndex:1];[enc setBuffer:MetalCtx::as_buf(sa) offset:0 atIndex:2];[enc setBuffer:MetalCtx::as_buf(ya) offset:0 atIndex:3];[enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N+31)/32,(T+31)/32,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      }else{
        F32ToF16Args fa{K,T,T,K};[enc setComputePipelineState:fx];[enc setBuffer:MetalCtx::as_buf(x) offset:0 atIndex:0];[enc setBuffer:MetalCtx::as_buf(xf) offset:0 atIndex:1];[enc setBytes:&fa length:sizeof(fa) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(size_t(T)*(K>>2),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        DeqF16Args da{K,N,0,RB,1,0};[enc setComputePipelineState:dw];[enc setBuffer:MetalCtx::as_buf(w) offset:0 atIndex:0];[enc setBuffer:MetalCtx::as_buf(wf) offset:0 atIndex:1];[enc setBytes:&da length:sizeof(da) atIndex:2];[enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];[enc setThreadgroupMemoryLength:16 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((N+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];ctx.end_encoder();
        [mm encodeToCommandBuffer:cb leftMatrix:mx rightMatrix:mw resultMatrix:my];
      }
      ctx.commit_and_wait();if(cb.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("GPU failure");
      double gpu=(cb.GPUEndTime-cb.GPUStartTime)*1000;
      if(!std::isfinite(gpu)||gpu<=0)throw std::runtime_error("GPU time unavailable");
      return{elapsed(start),gpu};
    };
    std::printf("SHAPE T=%u N=%u K=%u qtype=Q8_0 fixture_bytes=%zu allocation_bytes=%zu\n",T,N,K,size_t(N)*RB,ctx.total_allocated_bytes());std::fflush(stdout);
    // A warm per arm; paired timing median, order alternating.
    run(false);run(true);
    std::array<double,3> s{},a{},sg{},ag{};
    for(int trial=0;trial<3;trial++){
      Timing u,v; if(trial%2==0){u=run(false);v=run(true);}else{v=run(true);u=run(false);}
      s[trial]=u.wall;sg[trial]=u.gpu;a[trial]=v.wall;ag[trial]=v.gpu;
      std::printf("PAIR%d stock_wall_ms=%.3f stock_gpu_ms=%.3f a8_wall_ms=%.3f a8_gpu_ms=%.3f\n",trial,u.wall,u.gpu,v.wall,v.gpu);std::fflush(stdout);
    }
    // Sample 256 output coordinates incl ends; use actual GPU A8 code and scale.
    const auto*qa=static_cast<const int8_t*>(xa.cpu_ptr);const auto*ss=static_cast<const float*>(sa.cpu_ptr);
    const auto*y0=static_cast<const float*>(ys.cpu_ptr);const auto*y1=static_cast<const float*>(ya.cpu_ptr);
    double e0=0,e1=0,norm=0,ae=0,an=0,maxa=0,maxs=0,actmax=0,actnorm=0;
    std::vector<float>dwcpu(K),xrow(K);std::mt19937 idx(41);
    for(int j=0;j<256;j++){
      uint32_t t=j==0?0:j==1?T-1:idx()%T;
      uint32_t n=j==0?0:j==1?N-1:idx()%N;
      if(!dequant_row(8,wp+size_t(n)*RB,dwcpu.data(),K))return 6;
      StageA input;input.code.assign(qa+size_t(t)*K,qa+size_t(t+1)*K);
      for(uint32_t g=0;g<G;g++)input.scale.push_back(ss[size_t(t)*G+g]);
      double exact=0,fp16=0,absum=0;
      for(uint32_t k=0;k<K;k++){
        double v=xp[size_t(t)*K+k],w=dwcpu[k];
        exact+=v*w;absum+=std::abs(v*w);
        // Exact stock f16 quantization: use stored official conversion buffers.
        auto w16=static_cast<const uint16_t*>(wf.cpu_ptr)[size_t(n)*K+k];
        auto x16=static_cast<const uint16_t*>(xf.cpu_ptr)[size_t(t)*K+k];
        fp16+=double(fp16_bits_to_f32(w16))*fp16_bits_to_f32(x16);
        double v8=input.scale[k/32]*input.code[k],err=std::abs(v-v8);
        actmax=std::max(actmax,err);actnorm=std::max(actnorm,input.scale[k/32]*0.5001);
        if(err>input.scale[k/32]*0.5001+1e-7)return 7;
      }
      double q=dot_a8(8,std::span(wp+size_t(n)*RB,RB),input);
      size_t i=size_t(t)*N+n;double v0=y0[i],v1=y1[i];
      if(!std::isfinite(v0)||!std::isfinite(v1))return 8;
      // Loose enough for accum order, strict relative to sum-of-products magnitude.
      double d0=std::abs(v0-fp16),d1=std::abs(v1-q);
      maxs=std::max(maxs,d0);maxa=std::max(maxa,d1);
      if(d0>1e-3+2e-6*absum||d1>1e-3+2e-6*absum){std::printf("NUMERIC_FAIL %d %.9g %.9g threshold %.9g\n",j,d0,d1,1e-3+2e-6*absum);return 9;}
      e0+=(v0-exact)*(v0-exact);e1+=(v1-exact)*(v1-exact);norm+=exact*exact;ae+=(v1-q)*(v1-q);an+=q*q;
    }
    uint64_t after=1469598103934665603ULL;for(size_t i=0;i<size_t(N)*RB;i++)after=(after^wp[i])*1099511628211ULL;
    if(after!=witness)return 10;
    std::sort(s.begin(),s.end());std::sort(a.begin(),a.end());std::sort(sg.begin(),sg.end());std::sort(ag.begin(),ag.end());
    std::printf("PASS 256 output samples; stock_vs_FP32_relL2=%.8g A8_vs_FP32_relL2=%.8g A8_vs_quant_oracle_relL2=%.8g stock_kernel_maxabs=%.8g a8_kernel_maxabs=%.8g activation_maxabs=%.8g actbound_max=%.8g weights_unchanged=true\n",sqrt(e0/norm),sqrt(e1/norm),sqrt(ae/an),maxs,maxa,actmax,actnorm);
    std::printf("MEDIAN stock_wall_ms=%.3f a8_wall_ms=%.3f stock_gpu_ms=%.3f a8_gpu_ms=%.3f speedup=%.6f; only synthetic projection not model throughput\n",s[1],a[1],sg[1],ag[1],s[1]/a[1]);
  }catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 11;}}
}
