// Standalone opt-in microbenchmark: only tiny buffers, no model, no engine or API.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "nc_dispatch_x0.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cstdint>
using Clock=std::chrono::steady_clock;
static double us(){return std::chrono::duration<double,std::micro>(Clock::now().time_since_epoch()).count();}
static constexpr const char* src=R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void x0_dep(device uint* a [[buffer(0)]],uint i [[thread_position_in_grid]]){a[i]=a[i]+1u;}
)MSL";
struct Pass {double host_encode=0,host_commit=0,host_wait=0,host_wall=0,gpu=0;};
static bool trial(id<MTLDevice> dev,id<MTLCommandQueue> q,id<MTLComputePipelineState> ps,
                  uint32_t lanes,uint32_t dispatches,bool split,Pass& p){
    @autoreleasepool {
        auto b=[dev newBufferWithLength:size_t(lanes)*4 options:MTLResourceStorageModeShared];
        if(!b)return false;
        auto raw=static_cast<uint32_t*>(b.contents);
        std::fill(raw,raw+lanes,0);
        const double t0=us();
        // One existing serial encoder for the dependent chain, OR one fence
        // per dispatch as a separate negative-control timing mode.
        const uint32_t stages=split?dispatches:1;
        for(uint32_t stage=0;stage<stages;++stage){
            @autoreleasepool {
                const double encode0=us();
                auto cb=[q commandBuffer];
                if(!cb)return false;
                auto e=[cb computeCommandEncoder];if(!e)return false;
                [e setComputePipelineState:ps];[e setBuffer:b offset:0 atIndex:0];
                const uint32_t n=split?1:dispatches;
                for(uint32_t i=0;i<n;++i)
                    [e dispatchThreads:MTLSizeMake(lanes,1,1) threadsPerThreadgroup:MTLSizeMake(std::min(lanes,256u),1,1)];
                [e endEncoding];
                const double encode1=us();
                [cb commit];const double commit1=us();
                [cb waitUntilCompleted];const double wait1=us();
                if(cb.status!=MTLCommandBufferStatusCompleted||!ncslot::valid_gpu_span(cb.GPUStartTime,cb.GPUEndTime))return false;
                p.host_encode+=encode1-encode0;p.host_commit+=commit1-encode1;p.host_wait+=wait1-commit1;
                p.gpu+=(cb.GPUEndTime-cb.GPUStartTime)*1e6;
            }
        }
        p.host_wall=us()-t0;
        for(uint32_t i=0;i<lanes;++i)if(raw[i]!=dispatches)return false;
        return true;
    }
}
int main(int argc,char**argv){
    if(argc!=2||std::strcmp(argv[1],"--execute")!=0){
        puts("X0 prepared only; pass --execute after exclusive GPU maintenance authorization");return 2;
    }
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();if(!dev)return 2;
        auto q=[dev newCommandQueue];if(!q)return 2;
        NSError* err=nil;auto opts=[[MTLCompileOptions alloc]init];opts.fastMathEnabled=NO;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&err];
        if(!lib){fprintf(stderr,"MSL %s\n",[[err localizedDescription] UTF8String]);return 2;}
        auto ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"x0_dep"] error:&err];
        if(!ps||ps.maxTotalThreadsPerThreadgroup<256)return 2;
        constexpr std::array<uint32_t,7> counts={1,16,64,256,396,425,1024};
        constexpr unsigned reps=7;
        for(uint32_t lanes:{1u,32u,3072u}){
            Pass warm;if(!trial(dev,q,ps,lanes,16,false,warm))return 3;
            std::array<std::array<double,reps>,counts.size()> gpu{};
            // Alternate ascending/descending sweep across reps to reduce ordering bias.
            for(unsigned r=0;r<reps;++r)for(size_t i=0;i<counts.size();++i){
                const size_t j=r%2?counts.size()-1-i:i;Pass p;
                if(!trial(dev,q,ps,lanes,counts[j],false,p))return 3;
                gpu[j][r]=p.gpu;
                printf("X0 mode=serial_one_cb lanes=%u n=%u rep=%u encode_us=%.3f commit_us=%.3f wait_us=%.3f wall_us=%.3f gpu_span_us=%.3f valid=1\n",lanes,counts[j],r,p.host_encode,p.host_commit,p.host_wait,p.host_wall,p.gpu);
            }
            std::array<ncslot::DispatchX0Point,counts.size()> pts{};
            for(size_t i=0;i<counts.size();++i){
                std::sort(gpu[i].begin(),gpu[i].end());pts[i]={double(counts[i]),gpu[i][reps/2]};
                printf("X0_MEDIAN lanes=%u n=%u gpu_us=%.3f min_us=%.3f max_us=%.3f\n",lanes,counts[i],pts[i].gpu_us,gpu[i].front(),gpu[i].back());
            }
            auto fit=ncslot::fit_dispatch_x0(pts);if(!fit){fprintf(stderr,"X0 invalid fit lanes=%u\n",lanes);return 4;}
            printf("X0_FIT lanes=%u slope_us=%.6f intercept_us=%.3f r2=%.6f interpretation=dependent_tiny_work_proxy_not_model_delta\n",lanes,fit->slope_us,fit->intercept_us,fit->r2);
        }
        // Bounded fence/submit reference. Different execution schedule, not a model-speed comparison.
        for(uint32_t n:{1u,16u,64u})for(unsigned r=0;r<3;++r){
            Pass p;if(!trial(dev,q,ps,1,n,true,p))return 3;
            printf("X0 mode=split_cb_per_dispatch lanes=1 n=%u rep=%u encode_us=%.3f commit_us=%.3f wait_us=%.3f wall_us=%.3f gpu_span_us=%.3f valid=1\n",n,r,p.host_encode,p.host_commit,p.host_wait,p.host_wall,p.gpu);
        }
        puts("PASS X0 standalone dependent work and timestamps only; actual model delta NOT_VERIFIED");
    }
}
