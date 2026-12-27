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
using namespace metal;
struct Args { uint T,N,K; };
kernel void packed_q8_a8(device const uchar* W [[buffer(0)]],
                          device const char* X [[buffer(1)]],
                          device const float* S [[buffer(2)]],
                          device float* Y [[buffer(3)]],
                          constant Args& a [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if(i>=a.T*a.N)return;
    uint t=i/a.N,n=i%a.N,groups=a.K/32;
    float y=0;
    for(uint g=0;g<groups;g++){
        device const uchar* p=W+(n*groups+g)*34;
        ushort u=ushort(p[0])|(ushort(p[1])<<8);
        float d=float(as_type<half>(u));
        int acc=0;
        for(uint j=0;j<32;j++)acc+=int(X[t*a.K+g*32+j])*int(as_type<char>(p[2+j]));
        y+=d*S[t*groups+g]*float(acc);
    }
    Y[i]=y;
}
)MSL";
struct Args { uint32_t T,N,K; };
int main(int argc,char**argv){
  if(argc!=2||std::strcmp(argv[1],"--execute-authorized")){
    std::puts("NO_GPU_RUN: explicit isolated execution required");return 0;
  }
  @autoreleasepool {
    constexpr uint32_t T=128,N=17,K=256,G=K/32;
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
    [enc dispatchThreads:MTLSizeMake(T*N,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)return 8;
    auto*actual=static_cast<const float*>(yb.contents);double maxerr=0;
    for(size_t i=0;i<truth.size();i++){
      double err=std::abs(double(actual[i])-truth[i]);if(!std::isfinite(actual[i])||err>1e-3+2e-6*std::abs(truth[i])){std::fprintf(stderr,"GPU_DIFF_FAIL index=%zu err=%g\n",i,err);return 9;}
      maxerr=std::max(maxerr,err);
    }
    if(std::memcmp(w.data(),wb.contents,w.size()))return 10;
    std::printf("Runtime MSL packed Q8/A8 scalar ABI PASS %zu outputs maxabs=%g; NOT a tensor-kernel benchmark\n",truth.size(),maxerr);
  }
}
