#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <vector>
#include <algorithm>
int main(int argc,char**argv){@autoreleasepool{
 auto dev=MTLCreateSystemDefaultDevice(); NSError* err=nil;
 NSString* src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
 auto lib=[dev newLibraryWithSource:src options:nil error:&err];if(!lib){NSLog(@"%@",err);return 1;}
 auto q=[dev newCommandQueue]; unsigned K=argc>2?atoi(argv[2]):4096,R=argc>3?atoi(argv[3]):4096;
 struct {unsigned K,rows,ys,xs;} a{K,R,R,K};
 auto w=[dev newBufferWithLength:R*K/2 options:MTLResourceStorageModeShared];
 auto s=[dev newBufferWithLength:R*K/32*2 options:MTLResourceStorageModeShared];
 auto x=[dev newBufferWithLength:32*K*2 options:MTLResourceStorageModeShared];
 auto y=[dev newBufferWithLength:32*R*4 options:MTLResourceStorageModeShared];
 auto z=[dev newBufferWithLength:32*R*4 options:MTLResourceStorageModeShared];
 for(size_t i=0;i<w.length;i++)((unsigned char*)w.contents)[i]=(i*37+i/17)%256;
 for(size_t i=0;i<s.length/2;i++)((_Float16*)s.contents)[i]=0.01f+(i%13)*0.001f;
 for(size_t i=0;i<x.length/2;i++)((_Float16*)x.contents)[i]=float(int(i%97)-48)/64;
 for(int lanes:{2,4})for(int rt:{1,2})for(int sg:{8}){
 std::vector<double> times[2];
 for(int rep=0;rep<110;rep++){
 for(int m=0;m<2;m++){int mode=(m+rep)%2;
 NSString* name=mode?(rt==2 && sg==8?[NSString stringWithFormat:@"df2_mma4s_lanes_%d",lanes]:[NSString stringWithFormat:@"df2_mma4s_lanes_%d_%d_%d",lanes,rt,sg]):@"df2_mma4s_2_8";
 auto f=[lib newFunctionWithName:name];auto p=[dev newComputePipelineStateWithFunction:f error:&err];if(!p){NSLog(@"%@",err);return 2;}
 {auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:p];[e setBuffer:w offset:0 atIndex:0];[e setBuffer:s offset:0 atIndex:1];[e setBytes:&a length:sizeof(a) atIndex:4];
 for(int l=0;l<(mode?1:lanes);l++){[e setBuffer:x offset:l*8*K*2 atIndex:2];[e setBuffer:(mode?z:y) offset:l*8*R*4 atIndex:3];[e dispatchThreadgroups:MTLSizeMake(R/(mode?8*rt:16),1,1) threadsPerThreadgroup:MTLSizeMake(mode?sg*32:256,1,1)];}
 [e endEncoding];[cb commit];[cb waitUntilCompleted];if(cb.error){NSLog(@"%@",cb.error);return 3;}if(rep>=10)times[mode].push_back((cb.GPUEndTime-cb.GPUStartTime)*1000);}
 }
 }
 for(auto& v:times)std::sort(v.begin(),v.end());
 float maxerr=0;unsigned mismatch=0;for(unsigned i=0;i<lanes*8*R;i++){float u=((float*)y.contents)[i],v=((float*)z.contents)[i];if(!std::isfinite(u)||!std::isfinite(v))return 4;maxerr=fmaxf(maxerr,fabsf(u-v));mismatch+=u!=v;}
 printf("lanes=%d rt=%d sg=%d baseline_p50=%.4f fused_p50=%.4f speedup=%.3f baseline_p95=%.4f fused_p95=%.4f mismatch=%u maxerr=%g\n",lanes,rt,sg,times[0][50],times[1][50],times[0][50]/times[1][50],times[0][95],times[1][95],mismatch,maxerr);
 }
}}
