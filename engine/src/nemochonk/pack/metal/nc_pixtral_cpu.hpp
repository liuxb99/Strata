// Native Apple CPU-only bounded Pixtral GEMM/attention. No Metal objects or
// allocations. Reuse native GGUF tile reader, validated shape and exact CPU
// softmax. Accelerate per-thread single-threading prevents nested BLAS pools.
#pragma once
#include "nc_pixtral_linear.hpp"
#include "nc_pixtral_cpu_softmax.hpp"
#include <Accelerate/Accelerate.h>
#include <array>
#include <algorithm>
#include <dispatch/dispatch.h>
#include <cmath>
namespace strata::nemochonk {
inline bool nc_pixtral_cpu_workers(unsigned workers){return workers==1||workers==2||workers==4;}
inline bool nc_pixtral_cpu_gemm(const float* a,const float* b,float* c,
                               uint32_t m,uint32_t n,uint32_t k,uint32_t lda,uint32_t ldb,uint32_t ldc,
                               bool transpose_b,float scale,unsigned workers){
    if(!a||!b||!c||!m||m>128||!n||n>12100||!k||k>12100||
       lda<k||lda>12100||ldb<(transpose_b?k:n)||ldb>12100||ldc<n||ldc>12100||!nc_pixtral_cpu_workers(workers)||!std::isfinite(scale))return false;
    struct Task {
        const float* a;const float* b;float* c;
        uint32_t m,n,k,lda,ldb,ldc; bool trans; float scale; unsigned shards;
        std::array<bool,4> ok{};
    } task{a,b,c,m,n,k,lda,ldb,ldc,transpose_b,scale,std::min<unsigned>(workers,m),{}};
    auto work=[](void* p,size_t i){
        auto& t=*static_cast<Task*>(p);auto old=BLASGetThreading();
        if(BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)!=0)return;
        if(BLASGetThreading()!=BLAS_THREADING_SINGLE_THREADED){BLASSetThreading(old);return;}
        const uint32_t lo=uint32_t(i*t.m/t.shards),hi=uint32_t((i+1)*t.m/t.shards);
        // Row-major inputs, each shard reads shared immutable A/B and owns
        // distinct output rows. beta=0: do not incorporate prior scratch.
        cblas_sgemm(CblasRowMajor,CblasNoTrans,t.trans?CblasTrans:CblasNoTrans,
                    int(hi-lo),int(t.n),int(t.k),t.scale,t.a+size_t(lo)*t.lda,int(t.lda),
                    t.b,int(t.ldb),0.0f,t.c+size_t(lo)*t.ldc,int(t.ldc));
        t.ok[i]=BLASSetThreading(old)==0;
    };
    if(task.shards==1)work(&task,0);
    else dispatch_apply_f(task.shards,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),&task,work);
    for(unsigned i=0;i<task.shards;++i)if(!task.ok[i])return false;
    return true;
}
inline bool nc_pixtral_cpu_expand_q8(std::span<const uint8_t> raw,uint32_t k,uint32_t n,std::span<float> out){
    if(!k||k%32||!n||raw.size()!=size_t(k/32)*34*n||out.size()!=size_t(k)*n)return false;
    for(uint32_t r=0;r<n;++r)
        if(!nc_dq::dequant_row_f32(NcQuantType::Q8_0,raw.data()+size_t(r)*(k/32)*34,out.data()+size_t(r)*k,k))return false;
    return std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);});
}
inline bool nc_pixtral_cpu_linear(const NcPixtralSource& source,const std::string& name,
                                 std::span<const float> input,uint32_t rows,uint32_t tile_rows,
                                 uint64_t budget,unsigned workers,std::vector<float>& output,std::string& err,
                                 const std::function<bool()>& stopped,NcPixtralTiming* timing){
    if(!source.ready()||!nc_pixtral_cpu_workers(workers)){err="Pixtral CPU linear source or worker count invalid";return false;}
    const auto* t=source.header().find(name);GgufTensorInfo flat;
    if(t&&name=="v.patch_embd.weight"){flat=*t;flat.dims={588,2048};t=&flat;}
    NcPixtralLinearPlan p;
    if(!t||!nc_pixtral_linear_plan(*t,rows,tile_rows,budget,p,err)){if(!t)err="missing Pixtral tensor "+name;return false;}
    if(input.size_bytes()!=p.input_bytes){err="Pixtral CPU linear input size mismatch";return false;}
    // Same conservative staging budget as GPU route (CPU does not duplicate
    // MTL input/result). Only one packed/raw tile and one decoded weight tile.
    std::vector<uint8_t> raw(size_t(p.raw_tile_bytes));
    std::vector<float> w(size_t(p.weight_tile_bytes/4)),candidate(size_t(p.output_bytes/4));
    const auto check=[&](){if(stopped&&stopped()){err="stopped";return false;}return true;};
    const uint64_t rb=t->gguf_type==0?uint64_t(p.k)*4:t->gguf_type==30?uint64_t(p.k)*2:uint64_t(p.k/32)*34;
    for(uint32_t n0=0;n0<p.n;n0+=p.tile_n){
        if(!check())return false;
        const uint32_t n=std::min(p.tile_n,p.n-n0);const size_t elems=size_t(n)*p.k,nb=size_t(n*rb);
        const double read0=pixtral_ms();
        if(t->gguf_type==0){
            if(!source.header().read_slice(name,uint64_t(n0)*rb,w.data(),nb,err))return false;
        }else if(!source.header().read_slice(name,uint64_t(n0)*rb,raw.data(),nb,err))return false;
        if(timing)timing->read_ms+=pixtral_ms()-read0;
        const double expand0=pixtral_ms();
        if(t->gguf_type==30&&!nc_pixtral_expand_bf16_tile({raw.data(),nb},{w.data(),elems})){err="Pixtral CPU BF16 decode failed";return false;}
        if(t->gguf_type==8&&!nc_pixtral_cpu_expand_q8({raw.data(),nb},p.k,n,{w.data(),elems})){err="Pixtral CPU Q8_0 decode failed";return false;}
        if(!std::all_of(w.begin(),w.begin()+elems,[](float x){return std::isfinite(x);})){err="Pixtral CPU nonfinite weight";return false;}
        if(timing)timing->expand_ms+=pixtral_ms()-expand0;
        for(uint32_t r=0;r<p.m;r+=128){
            if(!check())return false;
            const uint32_t m=std::min(128u,p.m-r);const double t0=pixtral_ms();
            if(!nc_pixtral_cpu_gemm(input.data()+size_t(r)*p.k,w.data(),candidate.data()+size_t(r)*p.n+n0,
                                    m,n,p.k,p.k,p.k,p.n,true,1.0f,workers)){
                err="Pixtral CPU BLAS threading or shape rejected";return false;
            }
            if(timing){++timing->cpu_gemm_tiles;timing->cpu_gemm_ms+=pixtral_ms()-t0;}
            if(!check())return false;
            for(uint32_t i=0;i<m;++i){
                const float* out=candidate.data()+size_t(r+i)*p.n+n0;
                if(!std::all_of(out,out+n,[](float x){return std::isfinite(x);})){err="Pixtral CPU nonfinite linear result";return false;}
            }
        }
    }
    output.swap(candidate);return true;
}
inline bool nc_pixtral_cpu_attention(uint32_t N,const std::vector<float>& q,const std::vector<float>& k,const std::vector<float>& v,
                                 std::vector<float>& out,std::string& err,unsigned workers,
                                 const std::function<bool()>& stopped,NcPixtralTiming* timing){
    constexpr uint32_t heads=16,hd=128,H=heads*hd,tile=128;
    if(!N||N>12100||!nc_pixtral_cpu_workers(workers)||q.size()!=size_t(N)*H||k.size()!=q.size()||v.size()!=q.size()){
        err="Pixtral CPU attention geometry";return false;
    }
    std::vector<float> qb(size_t(N)*hd),kb(qb.size()),vb(qb.size()),scores(size_t(std::min(tile,N))*N),ob(size_t(std::min(tile,N))*hd),candidate(q.size());
    const auto check=[&](){if(stopped&&stopped()){err="stopped";return false;}return true;};
    auto mul=[&](const float* a,const float* b,float* c,uint32_t m,uint32_t n,uint32_t k,bool tr,float scale){
        if(!check())return false;const double t0=pixtral_ms();
        if(!nc_pixtral_cpu_gemm(a,b,c,m,n,k,k,tr?k:n,n,tr,scale,workers)){err="Pixtral CPU attention BLAS rejected";return false;}
        if(timing){++timing->cpu_gemm_tiles;timing->cpu_gemm_ms+=pixtral_ms()-t0;}
        return check();
    };
    for(uint32_t h=0;h<heads;++h){
        if(!check())return false;
        for(uint32_t i=0;i<N;++i){
            const size_t from=size_t(i)*H+h*hd,to=size_t(i)*hd;
            std::memcpy(qb.data()+to,q.data()+from,hd*4);std::memcpy(kb.data()+to,k.data()+from,hd*4);std::memcpy(vb.data()+to,v.data()+from,hd*4);
        }
        for(uint32_t p=0;p<N;p+=tile){
            const uint32_t m=std::min(tile,N-p);
            if(!mul(qb.data()+size_t(p)*hd,kb.data(),scores.data(),m,N,hd,true,1/std::sqrt(float(hd))))return false;
            const double t0=pixtral_ms();
            if(nc_cpu_softmax_tile(scores.data(),m,N,workers)!=NcCpuSoftmaxError::None){err="Pixtral CPU invalid attention softmax";return false;}
            if(timing){timing->softmax_ms+=pixtral_ms()-t0;if(workers>1)++timing->cpu_parallel_softmax_tiles;}
            if(!mul(scores.data(),vb.data(),ob.data(),m,hd,N,false,1.0f))return false;
            for(uint32_t r=0;r<m;++r){
                const float* x=ob.data()+size_t(r)*hd;
                if(!std::all_of(x,x+hd,[](float val){return std::isfinite(val);})){err="Pixtral CPU nonfinite attention";return false;}
                std::memcpy(candidate.data()+size_t(p+r)*H+h*hd,x,hd*4);
            }
        }
    }
    out.swap(candidate);return true;
}
} // namespace strata::nemochonk
