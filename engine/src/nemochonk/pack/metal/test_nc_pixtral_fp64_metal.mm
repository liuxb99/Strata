// Independent bounded fixture. Explicit opt-in only; no model or server.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "nc_pixtral_softmax.hpp"
#include "nc_pixtral_fp64_oracle.hpp"
#include <cstring>
#include <string_view>
using namespace ncvisoracle;
static bool compare_prob_rows(const char* label,std::span<const float> got,std::span<const double> ref,unsigned m,unsigned n){
    auto a=compare(got,ref);print(label,n,m,a);const double s=sumerr(got,m,n);std::printf("%s max_row_sum_err=%.17g\n",label,s);if(!prob_gate(a,s))return false;
    for(unsigned r=0;r<m;++r){auto p=got.subspan(size_t(r)*n,n);auto e=compare(p,ref.subspan(size_t(r)*n,n));
        std::printf("%s row=%u ",label,r);print("ROW",n,1,e);if(!prob_gate(e,sumerr(p,1,n)))return false;}
    return true;
}
int main(int argc,char** argv){
    if(argc!=2||std::string_view(argv[1])!="--run-metal"){fprintf(stderr,"Explicit --run-metal required; GPU not run\n");return 2;}
    @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();if(!dev)return 2;auto queue=[dev newCommandQueue];if(!queue)return 2;
    NSError* err=nil;auto opts=[[MTLCompileOptions alloc]init];opts.fastMathEnabled=NO;
    auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:nc_pixtral_softmax_msl] options:opts error:&err];
    if(!lib){fprintf(stderr,"MSL %s\n",[[err localizedDescription] UTF8String]);return 2;}
    auto ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nc_pixtral_softmax"] error:&err];
    if(!ps||ps.threadExecutionWidth!=32||ps.maxTotalThreadsPerThreadgroup<256||ps.staticThreadgroupMemoryLength>dev.maxThreadgroupMemoryLength)return 2;
    auto buf=[&](size_t bytes){return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];};
    auto fault=buf(4);if(!fault)return 2;auto f=static_cast<uint32_t*>(fault.contents);
    auto fence=[&](id<MTLCommandBuffer> cb,const char* tag){if(!cb)return false;[cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted||cb.error){fprintf(stderr,"%s fence failure\n",tag);return false;}if(cb.GPUStartTime>0&&cb.GPUEndTime>=cb.GPUStartTime)printf("%s GPU_ms=%.9g\n",tag,(cb.GPUEndTime-cb.GPUStartTime)*1000);else puts("GPU time NOT_VERIFIED");return true;};
    auto sm=[&](id<MTLCommandBuffer> cb,id<MTLBuffer> b,unsigned m,unsigned n){if(!cb||!b||!shape(m,n)||b.length<size_t(m)*n*4)return false;auto e=[cb computeCommandEncoder];if(!e)return false;
        [e setComputePipelineState:ps];[e setBuffer:b offset:0 atIndex:0];[e setBuffer:fault offset:0 atIndex:1];[e setBytes:&n length:4 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];return true;};
    for(auto n:direct_n){@autoreleasepool {
        auto x=logits(n);const auto count=x.size();auto b=buf((count+16)*4);if(!b)return 2;std::vector<float> cpu;std::vector<double> truth;
        if(!cpu_original(x,MAX_M,n,cpu)||!softmax64<float>(x,MAX_M,n,truth)||!compare_prob_rows("DIRECT_CPU",cpu,truth,MAX_M,n))return 3;
        std::memcpy(b.contents,x.data(),count*4);auto u=static_cast<uint32_t*>(b.contents);std::fill_n(u+count,16,0x5aa55aa5u);*f=0;
        auto cb=[queue commandBuffer];if(!sm(cb,b,MAX_M,n)||!fence(cb,"DIRECT_GPU")||*f)return 4;
        for(unsigned i=0;i<16;++i)if(u[count+i]!=0x5aa55aa5u)return 4;
        if(!compare_prob_rows("DIRECT_GPU",{static_cast<float*>(b.contents),count},truth,MAX_M,n))return 4;
        // One invalid row must fault and zero that row; remaining rows stay normalized.
        for(float invalid:{NAN,INFINITY,-INFINITY}){*f=0;std::memcpy(b.contents,x.data(),count*4);auto p=static_cast<float*>(b.contents);p[n+n-1]=invalid;
            cb=[queue commandBuffer];if(!sm(cb,b,MAX_M,n)||!fence(cb,"NONFINITE_NEGATIVE")||*f!=1)return 5;
            for(unsigned i=0;i<n;++i)if(p[n+i]!=0)return 5;
            for(unsigned r=0;r<MAX_M;++r)if(r!=1&&!prob_gate(compare({p+size_t(r)*n,n},{truth.data()+size_t(r)*n,n}),sumerr({p+size_t(r)*n,n},1,n)))return 5;
            for(unsigned i=0;i<16;++i)if(u[count+i]!=0x5aa55aa5u)return 5;
        }
    }}
    // Full A/B: identical Q,K,V FP32 bytes. Capture raw QK and GPU softmax in
    // the same CB, without host read before PV; snapshots are fixture-only.
    constexpr unsigned m=3,d=HEAD_DIM;
    auto desc=[](unsigned rows,unsigned cols){return [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:size_t(cols)*4 dataType:MPSDataTypeFloat32];};
    auto mat=[&](id<MTLBuffer> b,unsigned rows,unsigned cols){return [[MPSMatrix alloc]initWithBuffer:b descriptor:desc(rows,cols)];};
    auto mul=[&](id<MTLCommandBuffer> cb,MPSMatrix* a,MPSMatrix* b,MPSMatrix* out,bool transpose,unsigned rows,unsigned cols,unsigned k,float alpha){
        auto op=[[MPSMatrixMultiplication alloc]initWithDevice:dev transposeLeft:NO transposeRight:transpose resultRows:rows resultColumns:cols interiorColumns:k alpha:alpha beta:0];
        if(!cb||!a||!b||!out||!op)return false;[op encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:out];return true;};
    auto snap=[](id<MTLCommandBuffer> cb,id<MTLBuffer> src,id<MTLBuffer> dst,size_t size){if(!cb||!src||!dst||src.length<size||dst.length<size)return false;auto e=[cb blitCommandEncoder];if(!e)return false;[e copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:size];[e endEncoding];return true;};
    for(auto n:chain_n){@autoreleasepool {
        auto q=matrix(m,d,1),k=matrix(n,d,9),v=matrix(n,d,23);auto r64=qk64(q,k,m,n);std::vector<double> prob64;if(!softmax64<double>(r64,m,n,prob64))return 6;auto out64=pv64(prob64,v,m,n);
        const size_t sb=size_t(m)*n*4,ob=size_t(m)*d*4;
        auto qb=[dev newBufferWithBytes:q.data() length:q.size()*4 options:MTLResourceStorageModeShared];auto kb=[dev newBufferWithBytes:k.data() length:k.size()*4 options:MTLResourceStorageModeShared];auto vb=[dev newBufferWithBytes:v.data() length:v.size()*4 options:MTLResourceStorageModeShared];
        auto as=buf(sb),bs=buf(sb),raw=buf(sb),p_snap=buf(sb),ao=buf(ob),bo=buf(ob);if(!qb||!kb||!vb||!as||!bs||!raw||!p_snap||!ao||!bo)return 6;
        auto qm=mat(qb,m,d),km=mat(kb,n,d),vm=mat(vb,n,d),am=mat(as,m,n),bm=mat(bs,m,n),aom=mat(ao,m,d),bom=mat(bo,m,d);const float scale=1/std::sqrt(float(d));
        auto cb=[queue commandBuffer];if(!mul(cb,qm,km,am,true,m,n,d,scale)||!fence(cb,"CHAIN_A_QK"))return 6;
        auto a_raw=std::span<const float>(static_cast<const float*>(as.contents),size_t(m)*n);std::vector<float> a_saved(a_raw.begin(),a_raw.end()),ap;std::vector<double> same_a;
        if(!cpu_original(a_saved,m,n,ap)||!softmax64<float>(a_saved,m,n,same_a)||!compare_prob_rows("CHAIN_A_CPU_SOFTMAX_SAME_QK",ap,same_a,m,n))return 6;
        auto aq=compare(a_saved,r64);print("CHAIN_A_QK_FP64",n,m,aq);if(!pv_gate(aq))return 6;
        std::memcpy(as.contents,ap.data(),sb);cb=[queue commandBuffer];if(!mul(cb,am,vm,aom,false,m,d,n,1.0f)||!fence(cb,"CHAIN_A_PV"))return 6;
        *f=0;cb=[queue commandBuffer];if(!mul(cb,qm,km,bm,true,m,n,d,scale)||!snap(cb,bs,raw,sb)||!sm(cb,bs,m,n)||!snap(cb,bs,p_snap,sb)||!mul(cb,bm,vm,bom,false,m,d,n,1.0f)||!fence(cb,"CHAIN_B_QK_SOFTMAX_PV")||*f)return 7;
        auto braw=std::span<const float>(static_cast<const float*>(raw.contents),size_t(m)*n);auto bprob=std::span<const float>(static_cast<const float*>(p_snap.contents),size_t(m)*n);std::vector<double> same_b;
        if(!softmax64<float>(braw,m,n,same_b)||!compare_prob_rows("CHAIN_B_GPU_SOFTMAX_SAME_QK",bprob,same_b,m,n))return 7;
        auto bq=compare(braw,r64);print("CHAIN_B_QK_FP64",n,m,bq);if(!pv_gate(bq))return 7;
        std::vector<double> a64(a_saved.begin(),a_saved.end());print("CHAIN_QK_B_VS_A",n,m,compare(braw,a64));
        if(!compare_prob_rows("CHAIN_A_PROB_FULL_FP64",ap,prob64,m,n)||!compare_prob_rows("CHAIN_B_PROB_FULL_FP64",bprob,prob64,m,n))return 7;
        auto va=std::span<const float>(static_cast<const float*>(ao.contents),size_t(m)*d),vb2=std::span<const float>(static_cast<const float*>(bo.contents),size_t(m)*d);
        std::vector<double> ap64(ap.begin(),ap.end()),bp64(bprob.begin(),bprob.end());auto apv64=pv64(ap64,v,m,n),bpv64=pv64(bp64,v,m,n);
        auto aerr=compare(va,out64),berr=compare(vb2,out64),apverr=compare(va,apv64),bpverr=compare(vb2,bpv64);print("FULL_A_OUTPUT_FP64",n,m,aerr);print("FULL_B_OUTPUT_FP64",n,m,berr);print("PV_A_SAME_PROB_FP64",n,m,apverr);print("PV_B_SAME_PROB_FP64",n,m,bpverr);
        for(unsigned r=0;r<m;++r){auto ma=compare(va.subspan(size_t(r)*d,d),std::span<const double>(out64).subspan(size_t(r)*d,d));auto mb=compare(vb2.subspan(size_t(r)*d,d),std::span<const double>(out64).subspan(size_t(r)*d,d));printf("FULL_ROW_%u ",r);print("A",n,1,ma);printf("FULL_ROW_%u ",r);print("B",n,1,mb);if(!pv_gate(ma)||!pv_gate(mb))return 8;}
        if(!pv_gate(aerr)||!pv_gate(berr)||!pv_gate(apverr)||!pv_gate(bpverr))return 8;
        if(std::memcmp(qb.contents,q.data(),q.size()*4)||std::memcmp(kb.contents,k.data(),k.size()*4)||std::memcmp(vb.contents,v.data(),v.size()*4))return 8;
    }}
    puts("PASS synthetic FP64 oracle direct softmax and QK-softmax-PV only; real model, BF16 embeddings, OCR and end-to-end remain NOT_VERIFIED");return 0;
    }
}
