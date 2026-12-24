// Explicit opt-in standalone fixture. No model, no IPC, no server. Compile only by default.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "nc_q8_cohort_fixture.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string_view>
using namespace ncq8fixture;
using Clock=std::chrono::steady_clock;
struct Timing { double gpu_ms,wall_ms; };
static double percentile(std::vector<double> a,double p){std::sort(a.begin(),a.end());return a.at(size_t(std::ceil(p*a.size()))-1);}
int main(int argc,char** argv){
    if(argc!=3||std::string_view(argv[1])!="--run-metal"){fprintf(stderr,"explicit --run-metal /path/to/pinned/nc_kernels.metallib required; GPU not run\n");return 2;}
    @autoreleasepool {
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();if(!dev)return 3;
    NSError* err=nil;
    NSURL* url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
    id<MTLLibrary> lib=[dev newLibraryWithURL:url error:&err];if(!lib){fprintf(stderr,"library %s\n",[[err localizedDescription] UTF8String]);return 3;}
    id<MTLCommandQueue> queue=[dev newCommandQueue];if(!queue)return 3;
    std::array<id<MTLComputePipelineState>,4> ps{};
    for(unsigned i=0;i<4;++i){
        NSString* name=[NSString stringWithFormat:@"nc_gemv_q8_0_%u",i+1];
        id<MTLFunction> fn=[lib newFunctionWithName:name];if(!fn)return 3;
        ps[i]=[dev newComputePipelineStateWithFunction:fn error:&err];
        if(!ps[i]||[ps[i] threadExecutionWidth]!=32||[ps[i] maxTotalThreadsPerThreadgroup]<128){fprintf(stderr,"PSO %s\n",[[err localizedDescription] UTF8String]);return 3;}
    }
    auto w=weights(); auto wb=[dev newBufferWithBytes:w.data() length:w.size() options:MTLResourceStorageModeShared];
    const size_t xbytes=MAX_ROWS*K*sizeof(float), ybytes=MAX_ROWS*ROWS*sizeof(float);
    auto xb=[dev newBufferWithLength:xbytes+GUARD options:MTLResourceStorageModeShared];
    auto yb=[dev newBufferWithLength:ybytes+GUARD options:MTLResourceStorageModeShared];
    if(!wb||!xb||!yb||wb==xb||wb==yb||xb==yb)return 3;
    std::array<std::vector<float>,4> xs,truth,single;
    for(unsigned i=0;i<4;++i){xs[i]=input(i);for(unsigned r=0;r<ROWS;++r)truth[i].push_back(oracle(w,xs[i],r));}
    auto run=[&](std::span<const unsigned> order,std::vector<float>& output,Timing& t)->bool{
        if(!unique_rows(order))return false;
        const auto n=unsigned(order.size());GemvP p{ROWS,K,K,ROWS,n,0,Q8,0};
        if(!spans(p,wb.length,xb.length-GUARD,yb.length-GUARD))return false;
        const auto start=Clock::now();
        std::memset(xb.contents,0x5a,xb.length);
        for(unsigned i=0;i<n;++i)std::memcpy(static_cast<float*>(xb.contents)+i*K,xs[order[i]].data(),K*4);
        std::vector<uint8_t> x_snapshot(xb.length);std::memcpy(x_snapshot.data(),xb.contents,xb.length);
        auto* y=static_cast<uint32_t*>(yb.contents);std::fill_n(y,yb.length/4,CANARY);
        auto cb=[queue commandBuffer];if(!cb)return false;
        auto e=[cb computeCommandEncoder];if(!e)return false;
        [e setComputePipelineState:ps[n-1]];[e setBuffer:wb offset:0 atIndex:0];[e setBuffer:xb offset:0 atIndex:1];[e setBuffer:yb offset:0 atIndex:2];[e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((p.rows+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];
        [cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||cb.error){fprintf(stderr,"fence failure; no fixture reuse: %s\n",[[cb.error localizedDescription] UTF8String]);return false;}
        if(cb.GPUStartTime<=0||cb.GPUEndTime<=cb.GPUStartTime)return false;
        for(size_t i=size_t(n)*ROWS;i<yb.length/4;++i)if(y[i]!=CANARY)return false;
        if(std::memcmp(w.data(),wb.contents,w.size())||std::memcmp(x_snapshot.data(),xb.contents,xb.length))return false;
        output.assign(static_cast<float*>(yb.contents),static_cast<float*>(yb.contents)+n*ROWS);
        t.gpu_ms=(cb.GPUEndTime-cb.GPUStartTime)*1e3;t.wall_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();return true;
    };
    auto equal=[&](const float* actual,std::span<const float> expected)->bool{
        for(unsigned i=0;i<ROWS;++i){if(!std::isfinite(actual[i])||actual[i]!=expected[i]||
            (actual[i]!=0&&bits(actual[i])!=bits(expected[i])))return false;}
        return argmax({actual,ROWS})==argmax(expected);
    };
    // Explicit comparison against independent CPU oracle and per-row NT1.
    for(unsigned i=0;i<4;++i){std::array<unsigned,1> a{i};Timing t{};if(!run(a,single[i],t)||!equal(single[i].data(),truth[i])){fprintf(stderr,"FAIL NT1 row=%u\n",i);return 4;}}
    unsigned checked=0,bit_diffs=0,zero_sign_diffs=0;
    std::array<unsigned,4> perm{0,1,2,3};
    for(unsigned n=2;n<=4;++n){
        // All ordered subsets: 12 pairs, 24 triples and 24 quadruples.
        std::vector<std::vector<unsigned>> seen;
        do {std::vector<unsigned> order(perm.begin(),perm.begin()+n);if(std::find(seen.begin(),seen.end(),order)!=seen.end())continue;seen.push_back(order);
            std::vector<float> o;Timing t{};if(!run(order,o,t))return 5;
            for(unsigned i=0;i<n;++i){if(!equal(o.data()+i*ROWS,single[order[i]])||!equal(o.data()+i*ROWS,truth[order[i]])){fprintf(stderr,"FAIL batch=%u row=%u slot=%u\n",n,i,order[i]);return 5;}
                for(unsigned j=0;j<ROWS;++j)if(bits(o[i*ROWS+j])!=bits(single[order[i]][j])){++bit_diffs;if(o[i*ROWS+j]==0&&single[order[i]][j]==0)++zero_sign_diffs;}
            }++checked;
        }while(std::next_permutation(perm.begin(),perm.end()));
    }
    if(checked!=60||bit_diffs){fprintf(stderr,"FAIL ordered_subsets=%u bit_diffs=%u zero_sign_diffs=%u\n",checked,bit_diffs,zero_sign_diffs);return 6;}
    // Negative control: different identity's logits are not interchangeable.
    if(equal(single[0].data(),single[1]))return 7;
    printf("PASS %u ordered subsets, bit_diffs=%u, CPU oracle numeric exact, guard/source immutable, wrong-row negative control\n",checked,bit_diffs);
    // Low bounded ABBA: identical inputs, 10 paired iterations, no model or concurrent submit.
    for(unsigned n=2;n<=4;++n){
        std::vector<double> ag,aw,bg,bw;
        auto A=[&](){double g=0,wtime=0;for(unsigned i=0;i<n;++i){std::array<unsigned,1> r{i};std::vector<float> o;Timing t{};if(!run(r,o,t)||!equal(o.data(),single[i]))return false;g+=t.gpu_ms;wtime+=t.wall_ms;}ag.push_back(g);aw.push_back(wtime);return true;};
        auto B=[&](){std::array<unsigned,4> r{0,1,2,3};std::vector<float> o;Timing t{};if(!run(std::span<const unsigned>(r.data(),n),o,t))return false;for(unsigned i=0;i<n;++i)if(!equal(o.data()+i*ROWS,single[i]))return false;bg.push_back(t.gpu_ms);bw.push_back(t.wall_ms);return true;};
        for(unsigned i=0;i<10;++i){if(!(i%2?(B()&&A()):(A()&&B())))return 8;}
        printf("NT=%u reps=10 A_gpu_p50_ms=%.6f A_gpu_p95_ms=%.6f B_gpu_p50_ms=%.6f B_gpu_p95_ms=%.6f A_host_p50_ms=%.6f A_host_p95_ms=%.6f B_host_p50_ms=%.6f B_host_p95_ms=%.6f logical_weight_bytes_A=%zu B=%zu\n",n,percentile(ag,.5),percentile(ag,.95),percentile(bg,.5),percentile(bg,.95),percentile(aw,.5),percentile(aw,.95),percentile(bw,.5),percentile(bw,.95),n*w.size(),w.size());
    }
    puts("PASS synthetic native pure projection only; model, physical bandwidth, multi-slot decode, fairness and production NOT_VERIFIED");return 0;
    }
}
