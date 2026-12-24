#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "nc_pixtral_forward.hpp"
#include "nc_pixtral_softmax.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "../../../../third_party/stb/stb_image.h"
#include <memory>
#include <cstdlib>
#include <string_view>

namespace strata::nemochonk {
namespace {
// Native MPS per-head bidirectional attention. Only a bounded 128-query score tile exists;
// the stable softmax is shared-memory host math (same formula as upstream fallback).
bool attention(id<MTLDevice> dev,id<MTLCommandQueue> queue,uint32_t N,
               const std::vector<float>& q,const std::vector<float>& k,const std::vector<float>& v,
               std::vector<float>& out,std::string& err,const std::function<bool()>& stopped,NcPixtralTiming* timing,id<MTLComputePipelineState> gpu_softmax,uint32_t tile_group) {
    constexpr uint32_t heads=16,hd=128,H=heads*hd,tile=128;
    if(q.size()!=size_t(N)*H||k.size()!=q.size()||v.size()!=q.size()) {err="Pixtral attention size mismatch";return false;}
    const auto group_plan=nc_pixtral_tile_group_plan(N,tile_group);
    if(!group_plan||(tile_group>1&&!gpu_softmax)){err="Pixtral invalid attention group";return false;}
    out.resize(q.size());
    @autoreleasepool {
        const MTLResourceOptions opt=tile_group>1?(MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked):MTLResourceStorageModeShared;
        auto qb=[dev newBufferWithLength:size_t(N)*hd*4 options:opt];
        auto kb=[dev newBufferWithLength:size_t(N)*hd*4 options:opt];
        auto vb=[dev newBufferWithLength:size_t(N)*hd*4 options:opt];
        auto scores=[dev newBufferWithLength:size_t(std::min(tile,N))*N*4 options:opt];
        auto ob=[dev newBufferWithLength:group_plan->output_bytes options:opt];
        auto fault=gpu_softmax?[dev newBufferWithLength:sizeof(uint32_t) options:opt]:nil;
        if(!qb||!kb||!vb||!scores||!ob||(gpu_softmax&&!fault)){err="Pixtral attention allocation failed";return false;}
        auto desc=[](uint32_t r,uint32_t c){return [MPSMatrixDescriptor matrixDescriptorWithRows:r columns:c rowBytes:size_t(c)*4 dataType:MPSDataTypeFloat32];};
        auto encode_mul=[&](id<MTLCommandBuffer> cb,MPSMatrix* a,MPSMatrix* b,MPSMatrix* c,bool tr,uint32_t m,uint32_t n,uint32_t inner,float scale,NSMutableArray* keep_alive=nil) {
            auto mul=[[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:tr
                resultRows:m resultColumns:n interiorColumns:inner alpha:scale beta:0.0];
            if(!mul||!cb||!a||!b||!c){err="Pixtral attention command setup failed";return false;}
            if(keep_alive)[keep_alive addObject:mul];
            [mul encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
            return true;
        };
        auto fence=[&](id<MTLCommandBuffer> cb) {
            const double wait0=pixtral_ms();
            [cb commit];[cb waitUntilCompleted];
            if(timing){++timing->commands;timing->wait_ms+=pixtral_ms()-wait0;
                if(cb.GPUStartTime>0&&cb.GPUEndTime>=cb.GPUStartTime){++timing->gpu_timestamps;timing->gpu_ms+=(cb.GPUEndTime-cb.GPUStartTime)*1000;}}
            if(cb.status!=MTLCommandBufferStatusCompleted){err="Pixtral attention Metal command failed";return false;}
            return true;
        };
        auto dispatch=[&](MPSMatrix* a,MPSMatrix* b,MPSMatrix* c,bool tr,uint32_t m,uint32_t n,uint32_t inner,float scale) {
            auto cb=[queue commandBuffer];
            return encode_mul(cb,a,b,c,tr,m,n,inner,scale)&&fence(cb);
        };
        for(uint32_t h=0;h<heads;++h) {
            for(uint32_t i=0;i<N;++i) {
                const size_t s=size_t(i)*H+h*hd,d=size_t(i)*hd;
                std::memcpy(static_cast<float*>(qb.contents)+d,q.data()+s,hd*4);
                std::memcpy(static_cast<float*>(kb.contents)+d,k.data()+s,hd*4);
                std::memcpy(static_cast<float*>(vb.contents)+d,v.data()+s,hd*4);
            }
            auto km=[[MPSMatrix alloc] initWithBuffer:kb descriptor:desc(N,hd)];
            auto vm=[[MPSMatrix alloc] initWithBuffer:vb descriptor:desc(N,hd)];
            if(tile_group>1) {
                for(uint32_t p=0;p<N;) {
                    if(stopped&&stopped()){err="stopped";return false;}
                    @autoreleasepool {
                        const auto span=nc_pixtral_tile_group_span(N,tile_group,p);
                        if(!span){err="Pixtral invalid group span";return false;}
                        *static_cast<uint32_t*>(fault.contents)=0; // sticky for this entire group
                        auto cb=[queue commandBuffer];
                        if(!cb){err="Pixtral GPU attention group allocation failed";return false;}
                        NSMutableArray* keep_alive=[NSMutableArray arrayWithCapacity:5*span->tiles];
                        if(!keep_alive){err="Pixtral attention group lifetime allocation failed";return false;}
                        for(uint32_t local=0;local<span->rows;local+=tile) {
                            // Cancellation while encoding discards an uncommitted CB; no GPU
                            // resource is published. Once submitted, wait the entire group fence.
                            if(stopped&&stopped()){err="stopped";return false;}
                            const uint32_t m=std::min(tile,span->rows-local);
                            auto qm=[[MPSMatrix alloc] initWithBuffer:qb offset:size_t(p+local)*hd*4 descriptor:desc(m,hd)];
                            auto sm=[[MPSMatrix alloc] initWithBuffer:scores descriptor:desc(m,N)];
                            // Disjoint output for every tile, but one tracked score buffer reused
                            // only in sequence of QK -> softmax -> PV encoders on the same CB.
                            auto om=[[MPSMatrix alloc] initWithBuffer:ob offset:size_t(local)*hd*4 descriptor:desc(m,hd)];
                            if(!qm||!sm||!om){err="Pixtral attention group matrix allocation failed";return false;}
                            [keep_alive addObject:qm];[keep_alive addObject:sm];[keep_alive addObject:om];
                            if(!encode_mul(cb,qm,km,sm,true,m,N,hd,1/std::sqrt(float(hd)),keep_alive))return false;
                            auto encoder=[cb computeCommandEncoder];
                            if(!encoder){err="Pixtral GPU attention group softmax encoder failed";return false;}
                            [encoder setComputePipelineState:gpu_softmax];
                            [encoder setBuffer:scores offset:0 atIndex:0];
                            [encoder setBuffer:fault offset:0 atIndex:1];
                            [encoder setBytes:&N length:sizeof(N) atIndex:2];
                            [encoder dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                            [encoder endEncoding];
                            if(!encode_mul(cb,sm,vm,om,false,m,hd,N,1.0f,keep_alive))return false;
                        }
                        if(stopped&&stopped()){err="stopped";return false;}
                        bool complete=false;
                        @try { complete=fence(cb); }
                        @finally {
                            // For any exception between commit and fence, drain a submitted
                            // command before allowing group wrappers to leave this scope.
                            if(cb.status==MTLCommandBufferStatusCommitted||cb.status==MTLCommandBufferStatusScheduled)
                                [cb waitUntilCompleted];
                            // Explicit ARC use after the wait extends MPS wrapper lifetime.
                            (void)[keep_alive count];
                        }
                        // Never dereference shared output or fault data until successful completion.
                        const uint32_t bad=complete?*static_cast<const uint32_t*>(fault.contents):0;
                        const auto outcome=nc_pixtral_group_outcome(complete,bad,complete&&!bad&&stopped&&stopped());
                        if(outcome!=NcPixtralGroupOutcome::Publish){
                            if(complete&&bad)err="Pixtral invalid GPU attention group";
                            else if(outcome==NcPixtralGroupOutcome::Cancelled)err="stopped";
                            return false;
                        }
                        if(timing){timing->gpu_softmax_tiles+=span->tiles;++timing->gpu_attention_groups;}
                        auto* result=static_cast<const float*>(ob.contents);
                        for(uint32_t r=0;r<span->rows;++r)
                            std::memcpy(out.data()+size_t(p+r)*H+h*hd,result+size_t(r)*hd,hd*4);
                        p+=span->rows;
                    }
                }
                continue;
            }
            for(uint32_t p=0;p<N;p+=tile) {
                if(stopped&&stopped()){err="stopped";return false;}
                @autoreleasepool {
                    const uint32_t m=std::min(tile,N-p);
                    auto qm=[[MPSMatrix alloc] initWithBuffer:qb offset:size_t(p)*hd*4 descriptor:desc(m,hd)];
                    auto sm=[[MPSMatrix alloc] initWithBuffer:scores descriptor:desc(m,N)];
                    auto om=[[MPSMatrix alloc] initWithBuffer:ob descriptor:desc(m,hd)];
                    if(gpu_softmax) {
                        *static_cast<uint32_t*>(fault.contents)=0;
                        auto cb=[queue commandBuffer];
                        if(!encode_mul(cb,qm,km,sm,true,m,N,hd,1/std::sqrt(float(hd))))return false;
                        auto encoder=[cb computeCommandEncoder];
                        if(!encoder){err="Pixtral GPU softmax encoder failed";return false;}
                        [encoder setComputePipelineState:gpu_softmax];
                        [encoder setBuffer:scores offset:0 atIndex:0];
                        [encoder setBuffer:fault offset:0 atIndex:1];
                        [encoder setBytes:&N length:sizeof(N) atIndex:2];
                        [encoder dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                        [encoder endEncoding];
                        if(!encode_mul(cb,sm,vm,om,false,m,hd,N,1.0f)||!fence(cb))return false;
                        if(*static_cast<const uint32_t*>(fault.contents)!=0){err="Pixtral invalid GPU softmax";return false;}
                        if(timing){++timing->gpu_softmax_tiles;++timing->gpu_attention_groups;}
                    } else {
                        if(!dispatch(qm,km,sm,true,m,N,hd,1/std::sqrt(float(hd))))return false;
                        if(stopped&&stopped()){err="stopped";return false;}
                        const double softmax0=pixtral_ms();
                        auto* sc=static_cast<float*>(scores.contents);
                        for(uint32_t r=0;r<m;++r) {
                            auto* row=sc+size_t(r)*N;
                            float mx=-INFINITY;for(uint32_t c=0;c<N;++c){if(!std::isfinite(row[c])){err="Pixtral nonfinite attention";return false;}mx=std::max(mx,row[c]);}
                            double total=0;for(uint32_t c=0;c<N;++c){row[c]=std::exp(row[c]-mx);total+=row[c];}
                            if(!(total>0)||!std::isfinite(total)){err="Pixtral invalid softmax";return false;}
                            for(uint32_t c=0;c<N;++c)row[c]/=float(total);
                        }
                        if(timing)timing->softmax_ms+=pixtral_ms()-softmax0;
                        if(!dispatch(sm,vm,om,false,m,hd,N,1.0f))return false;
                    }
                    if(stopped&&stopped()){err="stopped";return false;}
                    auto* result=static_cast<const float*>(ob.contents);
                    for(uint32_t r=0;r<m;++r)
                        std::memcpy(out.data()+size_t(p+r)*H+h*hd,result+size_t(r)*hd,hd*4);
                }
            }
        }
    }
    return std::all_of(out.begin(),out.end(),[](float f){return std::isfinite(f);});
}
}

bool nc_pixtral_probe_file(const std::string& image,int& w,int& h,NcPixtralGeometry& g,std::string& err) {
    std::error_code ec;
    if(!std::filesystem::is_regular_file(image,ec)){err="Pixtral image is not a regular file";return false;}
    int channels=0;
    if(!stbi_info(image.c_str(),&w,&h,&channels)){err="Pixtral bad image header";return false;}
    return nc_pixtral_geometry(w,h,g,err);
}

bool nc_pixtral_mps_encode_file(const NcPixtralSource& source,const std::string& image,
    id<MTLDevice> dev,id<MTLCommandQueue> queue,uint64_t budget,std::vector<uint16_t>& embeds,
    NcPixtralGeometry& geometry,std::string& err,const std::function<bool()>& stopped,const std::function<void(const char*,double)>& progress) {
    if(!source.ready()||!dev||!queue||queue.device!=dev){err="Pixtral needs validated source and matching Metal queue";return false;}
    const double begin=pixtral_ms();
    double last_progress=begin;
    NcPixtralTiming timing;
    int w=0,h=0,ch=0;
    NcPixtralGeometry g;NcPixtralForwardPlan plan;
    uint32_t tile_group=1;
    if(!nc_pixtral_group_from_env(tile_group,err))return false;
    if(!nc_pixtral_probe_file(image,w,h,g,err)||!nc_pixtral_forward_plan(g,w,h,budget,plan,err,tile_group))return false;
    if(tile_group>1)std::fprintf(stderr,"[metal pixtral group plan] group=%u extra_output=%llu extra_workspace_reserve=%llu required=%llu\n",tile_group,(unsigned long long)plan.group_extra_output,(unsigned long long)plan.group_extra_workspace_reserve,(unsigned long long)plan.required);
    if(stopped&&stopped()){err="stopped";return false;}
    @autoreleasepool {
        @try {
            try {
                id<MTLComputePipelineState> gpu_softmax=nil;
                if(const char* enable=std::getenv("NC_PIXTRAL_GPU_SOFTMAX")) {
                    if(std::string_view(enable)!="0"&&std::string_view(enable)!="1"){
                        err="NC_PIXTRAL_GPU_SOFTMAX requires 0 or 1";return false;
                    }
                    if(std::string_view(enable)=="1"){
                        NSError* ns_err=nil;
                        MTLCompileOptions* opts=[[MTLCompileOptions alloc]init];opts.fastMathEnabled=NO;
                        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:nc_pixtral_softmax_msl] options:opts error:&ns_err];
                        if(!lib){err=std::string("Pixtral GPU softmax source: ")+(ns_err?[[ns_err localizedDescription] UTF8String]:"unknown");return false;}
                        auto fn=[lib newFunctionWithName:@"nc_pixtral_softmax"];
                        if(!fn){err="Pixtral GPU softmax missing function";return false;}
                        gpu_softmax=[dev newComputePipelineStateWithFunction:fn error:&ns_err];
                        if(!gpu_softmax||gpu_softmax.threadExecutionWidth!=32||gpu_softmax.maxTotalThreadsPerThreadgroup<256||
                            gpu_softmax.staticThreadgroupMemoryLength>dev.maxThreadgroupMemoryLength) {
                            err="Pixtral GPU softmax unsupported pipeline";return false;
                        }
                    }
                }
                if(stopped&&stopped()){err="stopped";return false;}
                std::unique_ptr<uint8_t,decltype(&stbi_image_free)> rgb(stbi_load(image.c_str(),&w,&h,&ch,3),stbi_image_free);
                if(!rgb){err="Pixtral image decode failed";return false;}
                NcPixtralGeometry actual;
                if(!nc_pixtral_geometry(w,h,actual,err)||actual.width!=g.width||actual.height!=g.height||
                    uint64_t(w)*h*3!=plan.decoded_rgb){err="Pixtral image changed after header";return false;}
                std::vector<float> chw;
                if(!nc_pixtral_preprocess(source,rgb.get(),size_t(w)*h*3,w,h,actual,chw,err))return false;
                rgb.reset();
                const uint32_t N=g.patch_count,M=g.merged_count,H=2048,F=6144,P=3072,hd=128;
                const auto cfg=source.config();
                auto milestone=[&](const char* stage){if(progress)progress(stage,pixtral_ms()-begin);last_progress=pixtral_ms();};
                auto cancel=[&](){
                    if(stopped&&stopped()){err="stopped";return true;}
                    if(progress&&pixtral_ms()-last_progress>=1000)milestone("encoding");
                    return false;
                };
                auto linear=[&](const std::string& name,const std::vector<float>& in,uint32_t rows,std::vector<float>& out) {
                    return !cancel()&&nc_pixtral_mps_linear(source,name,dev,queue,in,rows,128,plan.linear_stage,out,err,cancel,&timing);
                };
                std::vector<float> patches(size_t(N)*588),x;
                for(int py=0;py<g.patch_rows;++py)for(int px=0;px<g.patch_cols;++px) {
                    auto* dst=patches.data()+size_t(py*g.patch_cols+px)*588;
                    for(int c=0;c<3;++c)for(int ky=0;ky<14;++ky)
                        std::memcpy(dst+c*196+ky*14,chw.data()+size_t(c)*g.width*g.height+
                            size_t(py*14+ky)*g.width+px*14,14*4);
                }
                const double patch0=pixtral_ms();
                std::fprintf(stderr,"[metal pixtral timing] preprocess_patchify_ms=%.3f shape=%dx%d N=%u\n",patch0-begin,g.width,g.height,N);
                if(!linear("v.patch_embd.weight",patches,N,x))return false;
                std::fprintf(stderr,"[metal pixtral timing] patch_embedding_ms=%.3f\n",pixtral_ms()-patch0);
                milestone("patch_complete");
                std::vector<float> norm;
                if(!source.header().read_tensor_f32("v.pre_ln.weight",norm,err))return false;
                nc_mmproj_rmsnorm_inplace(x.data(),norm.data(),N,H,cfg.norm_eps);
                std::vector<float> cos(size_t(N)*hd),sin(cos.size());
                nc_mmproj_build_2d_rope(g.patch_rows,g.patch_cols,hd,cfg.rope_freq_base,cos.data(),sin.data());
                std::vector<float> z,q,k,v,a,p,gate,up,ff;
                for(int b=0;b<30;++b) {
                    if(cancel())return false;
                    const double layer0=pixtral_ms();
                    const auto bp="v.blk."+std::to_string(b);
                    if(!source.header().read_tensor_f32(bp+".ln1.weight",norm,err))return false;
                    z=x;nc_mmproj_rmsnorm_inplace(z.data(),norm.data(),N,H,cfg.norm_eps);
                    if(!linear(bp+".attn_q.weight",z,N,q)||!linear(bp+".attn_k.weight",z,N,k)||!linear(bp+".attn_v.weight",z,N,v))return false;
                    nc_mmproj_apply_2d_rope(q.data(),N,16,hd,cos.data(),sin.data());
                    nc_mmproj_apply_2d_rope(k.data(),N,16,hd,cos.data(),sin.data());
                    const double attn0=pixtral_ms();
                    if(!attention(dev,queue,N,q,k,v,a,err,cancel,&timing,gpu_softmax,tile_group)||!linear(bp+".attn_out.weight",a,N,p))return false;
                    const double attn_ms=pixtral_ms()-attn0;
                    for(size_t i=0;i<x.size();++i)x[i]+=p[i];
                    if(!source.header().read_tensor_f32(bp+".ln2.weight",norm,err))return false;
                    z=x;nc_mmproj_rmsnorm_inplace(z.data(),norm.data(),N,H,cfg.norm_eps);
                    if(!linear(bp+".ffn_gate.weight",z,N,gate)||!linear(bp+".ffn_up.weight",z,N,up))return false;
                    ff.resize(size_t(N)*F);
                    for(size_t i=0;i<ff.size();++i){const float t=gate[i];ff[i]=(t/(1+std::exp(-t)))*up[i];}
                    if(!linear(bp+".ffn_down.weight",ff,N,p))return false;
                    for(size_t i=0;i<x.size();++i)x[i]+=p[i];
                    std::fprintf(stderr,"[metal pixtral timing] layer=%d attention_out_ms=%.3f wall_ms=%.3f\n",b,attn_ms,pixtral_ms()-layer0);
                    milestone("layer_complete");
                }
                const double projector0=pixtral_ms();
                if(!source.header().read_tensor_f32("mm.input_norm.weight",norm,err))return false;
                nc_mmproj_rmsnorm_inplace(x.data(),norm.data(),N,H,cfg.norm_eps);
                std::vector<float> cat(size_t(M)*8192);
                for(int my=0;my<g.merged_rows;++my)for(int mx=0;mx<g.merged_cols;++mx) {
                    auto* dst=cat.data()+size_t(my*g.merged_cols+mx)*8192;
                    for(uint32_t c=0;c<H;++c)for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx)
                        dst[c*4+dy*2+dx]=x[(size_t((my*2+dy)*g.patch_cols+mx*2+dx)*H)+c];
                }
                std::vector<float> merged,p1,p2,brk;
                if(!linear("mm.patch_merger.weight",cat,M,merged)||!linear("mm.1.weight",merged,M,p1))return false;
                for(auto& t:p1)t=0.5f*t*(1+std::erff(t*0.7071067811865475f));
                if(!linear("mm.2.weight",p1,M,p2)||!source.header().read_tensor_f32("v.token_embd.img_break",brk,err))return false;
                double projected_ss=0;uint64_t nonzero=0;
                for(float val:p2) {
                    const auto bf=nc_dq::f32_to_bf16_rn(val);
                    const float rounded=nc_dq::bf16_to_f32(bf);
                    if(!std::isfinite(rounded)){err="Pixtral nonfinite projected BF16 embedding";return false;}
                    projected_ss+=double(rounded)*rounded;
                    if(rounded!=0)++nonzero;
                }
                if(!nonzero||!std::isfinite(projected_ss)){err="Pixtral all-zero/invalid projected embeddings";return false;}
                std::fprintf(stderr,"[metal pixtral projection] %dx%d merged=%u embeds=%u scalar_nonzero=%llu/%zu rms=%.7g precision=mps-fp32->bf16\n",
                    g.width,g.height,g.merged_count,g.image_embeddings,(unsigned long long)nonzero,p2.size(),
                    std::sqrt(projected_ss/double(p2.size())));
                std::vector<uint16_t> candidate(size_t(g.image_embeddings)*P);
                size_t pos=0;
                for(int row:nc_pixtral_sequence(g)) {
                    if(row==-2)break;
                    const float* t=row==-1?brk.data():p2.data()+size_t(row)*P;
                    for(uint32_t d=0;d<P;++d){if(!std::isfinite(t[d])){err="Pixtral nonfinite embedding";return false;}candidate[pos++]=nc_dq::f32_to_bf16_rn(t[d]);}
                }
                if(pos!=candidate.size()){err="Pixtral embedding count mismatch";return false;}
                if(cancel())return false;
                std::fprintf(stderr,"[metal pixtral timing] projector_ms=%.3f wall_ms=%.3f read_ms=%.3f expand_ms=%.3f copy_ms=%.3f wait_ms=%.3f gpu_ms=%.3f gpu_timestamps=%llu commands=%llu softmax_ms=%.3f gpu_softmax_tiles=%llu gpu_attention_groups=%llu tile_group=%u\n",
                    pixtral_ms()-projector0,pixtral_ms()-begin,timing.read_ms,timing.expand_ms,timing.copy_ms,timing.wait_ms,timing.gpu_ms,
                    (unsigned long long)timing.gpu_timestamps,(unsigned long long)timing.commands,timing.softmax_ms,(unsigned long long)timing.gpu_softmax_tiles,(unsigned long long)timing.gpu_attention_groups,tile_group);
                milestone("encoder_complete");
                embeds.swap(candidate);geometry=g;return true;
            }catch(const std::bad_alloc&){err="Pixtral host allocation failed";return false;}
        }@catch(NSException* e) {const char* reason=[[e reason] UTF8String];err=std::string("Pixtral MPS error: ")+(reason?reason:"unknown");return false;}
    }
}
} // namespace strata::nemochonk
