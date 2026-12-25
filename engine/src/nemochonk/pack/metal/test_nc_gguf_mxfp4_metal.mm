#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=2)return 2;
 id<MTLDevice>d=MTLCreateSystemDefaultDevice(); NSError*e=nil;
 NSString*s=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&e]; if(!s)return 3;
 s=[s stringByAppendingString:@"\nkernel void mxfixture(device const uchar* w [[buffer(0)]],device float* y [[buffer(1)]],constant uint& k [[buffer(2)]],uint i [[thread_position_in_grid]]){uint row=i/(k/8u), j=i%(k/8u);device const uchar* r=w+ulong(row)*(k/32u)*17ul;float a[8];float scale=nc_dec8t<46>(r,r,j/32u,j%32u,r,a);for(uint v=0;v<8;v++)y[i*8u+v]=a[v]*scale;}\n"];
 MTLCompileOptions*o=[MTLCompileOptions new];o.languageVersion=MTLLanguageVersion4_0;o.fastMathEnabled=NO;o.preprocessorMacros=@{};
 id<MTLLibrary>l=[d newLibraryWithSource:s options:o error:&e];if(!l){fprintf(stderr,"compile: %s\n",e.localizedDescription.UTF8String);return 4;}
 printf("symbols=%lu\n",(unsigned long)l.functionNames.count);fflush(stdout);
 for(NSString*n in @[@"nc_expert_gemv_iq",@"nc_expert_gemm_mpp_iq_32",@"nc_expert_gemm_mpp_iq_32h",@"nc_expert_gemm_mpp_iq_32_acth",@"nc_moe_fused_iq",@"nc_moe_fused_dedup_iq"]){id<MTLFunction>f=[l newFunctionWithName:n];if(!f){fprintf(stderr,"missing %s\n",n.UTF8String);return 5;}id<MTLComputePipelineState>p=[d newComputePipelineStateWithFunction:f error:&e];if(!p){fprintf(stderr,"pso %s %s\n",n.UTF8String,e.localizedDescription.UTF8String);return 6;}}
 id<MTLComputePipelineState>p=[d newComputePipelineStateWithFunction:[l newFunctionWithName:@"mxfixture"] error:&e];if(!p)return 7;
 id<MTLCommandQueue>q=[d newCommandQueue];
 const int8_t table[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
 uint64_t total=0;
 for(uint32_t k:{768u,4096u}){
 const uint32_t r=64,n=r*k,bs=n/32;std::vector<uint8_t>w(bs*17);std::vector<float>expected(n);
 for(uint32_t b=0;b<bs;b++){uint8_t ex=100+b%45;w[b*17]=ex;float scale=std::ldexp(1.f,int(ex)-128);for(uint32_t j=0;j<16;j++){uint8_t x=(j+b)%16,y=(j*7+b*3+1)%16;w[b*17+1+j]=x|(y<<4);expected[b*32+j]=float(table[x])*scale;expected[b*32+16+j]=float(table[y])*scale;}}
 id<MTLBuffer>wb=[d newBufferWithBytes:w.data() length:w.size() options:MTLResourceStorageModeShared];
 id<MTLBuffer>yb=[d newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
 id<MTLCommandBuffer>cb=[q commandBuffer];id<MTLComputeCommandEncoder>en=[cb computeCommandEncoder];[en setComputePipelineState:p];[en setBuffer:wb offset:0 atIndex:0];[en setBuffer:yb offset:0 atIndex:1];[en setBytes:&k length:4 atIndex:2];[en dispatchThreads:MTLSizeMake(n/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[en endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)return 8;
 float*y=(float*)yb.contents;for(uint32_t j=0;j<n;j++)if(y[j]!=expected[j]){fprintf(stderr,"mismatch %u %g %g\n",j,y[j],expected[j]);return 9;}total+=n;
 printf("k=%u rows=%u values=%u exact PASS\n",k,r,n);fflush(stdout);
 }printf("native exact %llu PASS\n",(unsigned long long)total);
 return 0;}}
