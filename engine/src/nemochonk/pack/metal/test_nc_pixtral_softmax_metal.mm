// Standalone fixture: no model payload or production service.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "nc_pixtral_softmax.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <limits>

int main(){ @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();if(!dev)return 2;
    auto queue=[dev newCommandQueue];if(!queue)return 2;
    NSError* err=nil;auto opts=[[MTLCompileOptions alloc]init];opts.fastMathEnabled=NO;
    auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:nc_pixtral_softmax_msl] options:opts error:&err];
    if(!lib){fprintf(stderr,"MSL %s\n",[[err localizedDescription] UTF8String]);return 2;}
    auto ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nc_pixtral_softmax"] error:&err];
    if(!ps||ps.threadExecutionWidth!=32||ps.maxTotalThreadsPerThreadgroup<256){fprintf(stderr,"PSO %s\n",[[err localizedDescription] UTF8String]);return 2;}
    constexpr uint32_t m=7;
    for(uint32_t n:{1u,31u,128u,256u,257u,1024u,2000u,5624u,12100u}){
        auto a=[dev newBufferWithLength:size_t(m)*n*4 options:MTLResourceStorageModeShared];
        auto f=[dev newBufferWithLength:4 options:MTLResourceStorageModeShared];if(!a||!f)return 2;
        auto p=static_cast<float*>(a.contents);auto fault=static_cast<uint32_t*>(f.contents);
        auto run=[&](){
            *fault=0;auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:ps];[e setBuffer:a offset:0 atIndex:0];[e setBuffer:f offset:0 atIndex:1];[e setBytes:&n length:4 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];[cb commit];[cb waitUntilCompleted];return cb.status==MTLCommandBufferStatusCompleted;
        };
        for(uint32_t r=0;r<m;++r)for(uint32_t i=0;i<n;++i){
            float x=float(int((i*137+11*r)%201)-100)*0.0625f;
            if(r==0)x=1000+x; // stable despite enormous positive shift
            if(r==1)x=-1000+x;
            if(r==2)x=0;
            if(r==3)x=i? -1000.0f:1000.0f; // underflow safe
            if(r==4)x=float(i%9)*0.00001f;
            p[size_t(r)*n+i]=x;
        }
        std::vector<float> ref(p,p+size_t(m)*n);
        for(uint32_t r=0;r<m;++r){
            auto begin=ref.data()+size_t(r)*n;float mx=*std::max_element(begin,begin+n);
            double total=0;for(uint32_t i=0;i<n;++i){begin[i]=std::exp(begin[i]-mx);total+=begin[i];}
            for(uint32_t i=0;i<n;++i)begin[i]/=float(total);
        }
        if(!run()||*fault)return 3;
        double max_abs=0,max_sum_error=0;
        for(uint32_t r=0;r<m;++r){
            double sum=0;
            for(uint32_t i=0;i<n;++i){size_t idx=size_t(r)*n+i;if(!std::isfinite(p[idx]))return 3;sum+=p[idx];max_abs=std::max(max_abs,std::abs(double(p[idx])-ref[idx]));}
            max_sum_error=std::max(max_sum_error,std::abs(sum-1));
        }
        printf("N=%u rows=%u max_abs=%.9g max_sum_error=%.9g\n",n,m,max_abs,max_sum_error);
        if(max_abs>2e-6||max_sum_error>2e-6)return 4; // fixed fixture bound; not model QC
        for(float invalid:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
            std::fill(p,p+size_t(m)*n,0);p[n+(n-1)]=invalid;
            if(!run()||*fault!=1)return 5;
            for(uint32_t i=0;i<n;++i)if(p[n+i]!=0.0f)return 5;
        }
    }
    puts("PASS GPU softmax fixture only; real model/BF16/quality NOT_VERIFIED");return 0;
}}
