// Native Metal/MPS tiled projection, isolated from the existing text metallib.
// The upstream Metal text graph's MPS path establishes the row-major/transposed-W convention.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "nc_pixtral_linear.hpp"
#include <new>

namespace strata::nemochonk {
namespace {
// Private validated tile core. Reader is supplied solely by the checked GGUF wrapper
// or an isolated synthetic fixture in this translation unit; no public reader API.
template<class Read>
bool nc_pixtral_mps_linear_tiles(const NcPixtralLinearPlan& p,uint32_t gguf_type,Read&& read,
                          id<MTLDevice> dev,id<MTLCommandQueue> queue,std::span<const float> input,
                          std::vector<float>& output,std::string& err,const std::function<bool()>& stopped,
                          NcPixtralTiming* timing,uint32_t group) {
    const auto gp=nc_pixtral_linear_group_plan(p.m,p.k,p.n,p.tile_n,group);
    if(!gp){err="Pixtral invalid linear group";return false;}
    if(input.size_bytes()!=p.input_bytes){err="Pixtral linear input size mismatch";return false;}
    if(p.input_bytes>dev.maxBufferLength || p.weight_tile_bytes>dev.maxBufferLength ||
       p.result_tile_bytes>dev.maxBufferLength) {err="Pixtral linear exceeds Metal maxBufferLength";return false;}
    @autoreleasepool {
        try {
            if(stopped&&stopped()){err="stopped";return false;}
            const double copy0=pixtral_ms();
            auto a=[dev newBufferWithBytes:input.data() length:p.input_bytes options:MTLResourceStorageModeShared];
            auto w=[dev newBufferWithLength:p.weight_tile_bytes options:MTLResourceStorageModeShared];
            auto y=[dev newBufferWithLength:p.result_tile_bytes options:MTLResourceStorageModeShared];
            if(timing)timing->copy_ms+=pixtral_ms()-copy0;
            if(!a||!w||!y){err="Pixtral linear Metal buffer allocation failed";return false;}
            std::vector<uint8_t> raw(size_t(p.raw_tile_bytes));
            // Publish output only after *all* command buffers complete successfully.
            std::vector<float> candidate(size_t(p.output_bytes/4));
            MPSMatrixDescriptor* ad=[MPSMatrixDescriptor matrixDescriptorWithRows:p.m columns:p.k
                rowBytes:size_t(p.k)*4 dataType:MPSDataTypeFloat32];
            MPSMatrix* am=[[MPSMatrix alloc] initWithBuffer:a descriptor:ad];
            if(group>1) {
                // Unique staging for each concurrently encoded tile. The CPU must
                // not overwrite a shared weight/result tile before the group fence.
                NSMutableArray<id<MTLBuffer>>* ws=[NSMutableArray arrayWithCapacity:gp->slots];
                NSMutableArray<id<MTLBuffer>>* ys=[NSMutableArray arrayWithCapacity:gp->slots];
                if(!ws||!ys||!am){err="Pixtral linear group setup failed";return false;}
                [ws addObject:w];[ys addObject:y];
                for(uint32_t j=1;j<gp->slots;++j){
                    auto wj=[dev newBufferWithLength:p.weight_tile_bytes options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
                    auto yj=[dev newBufferWithLength:p.result_tile_bytes options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
                    if(!wj||!yj){err="Pixtral linear group Metal buffer allocation failed";return false;}
                    [ws addObject:wj];[ys addObject:yj];
                }
                for(uint32_t n0=0;n0<p.n;) {
                    @autoreleasepool {
                        const auto span=nc_pixtral_linear_group_span(p.n,p.tile_n,group,n0);
                        if(!span||span->tiles>gp->slots){err="Pixtral invalid linear group span";return false;}
                        if(stopped&&stopped()){err="stopped";return false;}
                        auto cb=[queue commandBuffer];
                        auto hold=[NSMutableArray arrayWithCapacity:3*span->tiles];
                        if(!cb||!hold){err="Pixtral linear group command setup failed";return false;}
                        for(uint32_t j=0;j<span->tiles;++j){
                            if(stopped&&stopped()){err="stopped";return false;}
                            const uint32_t begin=n0+j*p.tile_n,n=std::min(p.tile_n,p.n-begin);
                            const size_t elems=size_t(n)*p.k;
                            auto wj=ws[j];auto yj=ys[j];
                            const double read0=pixtral_ms();
                            if(gguf_type==30){
                                const size_t bytes=elems*2;
                                if(!read(uint64_t(begin)*p.k*2,raw.data(),bytes,err))return false;
                                if(timing)timing->read_ms+=pixtral_ms()-read0;
                                const double expand0=pixtral_ms();
                                if(!nc_pixtral_expand_bf16_tile(std::span<const uint8_t>(raw.data(),bytes),std::span<float>(static_cast<float*>(wj.contents),elems))){err="Pixtral linear group BF16 expansion failed";return false;}
                                if(timing)timing->expand_ms+=pixtral_ms()-expand0;
                            } else {
                                if(!read(uint64_t(begin)*p.k*4,wj.contents,elems*4,err))return false;
                                if(timing)timing->read_ms+=pixtral_ms()-read0;
                            }
                            auto wd=[MPSMatrixDescriptor matrixDescriptorWithRows:n columns:p.k rowBytes:size_t(p.k)*4 dataType:MPSDataTypeFloat32];
                            auto yd=[MPSMatrixDescriptor matrixDescriptorWithRows:p.m columns:n rowBytes:size_t(n)*4 dataType:MPSDataTypeFloat32];
                            auto wm=[[MPSMatrix alloc]initWithBuffer:wj descriptor:wd];auto ym=[[MPSMatrix alloc]initWithBuffer:yj descriptor:yd];
                            auto mul=[[MPSMatrixMultiplication alloc]initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:p.m resultColumns:n interiorColumns:p.k alpha:1.0 beta:0.0];
                            if(!wm||!ym||!mul){err="Pixtral linear group matrix setup failed";return false;}
                            [hold addObject:wm];[hold addObject:ym];[hold addObject:mul];
                            [mul encodeToCommandBuffer:cb leftMatrix:am rightMatrix:wm resultMatrix:ym];
                        }
                        if(stopped&&stopped()){err="stopped";return false;}
                        const double wait0=pixtral_ms();
                        @try{[cb commit];[cb waitUntilCompleted];}
                        @finally{
                            if(cb.status==MTLCommandBufferStatusCommitted||cb.status==MTLCommandBufferStatusScheduled)[cb waitUntilCompleted];
                            (void)[hold count];
                        }
                        if(timing){++timing->commands;timing->wait_ms+=pixtral_ms()-wait0;
                            if(cb.GPUStartTime>0&&cb.GPUEndTime>=cb.GPUStartTime){++timing->gpu_timestamps;timing->gpu_ms+=(cb.GPUEndTime-cb.GPUStartTime)*1000;}}
                        const bool completed=cb.status==MTLCommandBufferStatusCompleted&&!cb.error;
                        const bool cancelled=completed&&stopped&&stopped();
                        if(!nc_pixtral_linear_group_publish(completed,cancelled,true)){err=completed?"stopped":"Pixtral linear group command failed";return false;}
                        const double result0=pixtral_ms();
                        for(uint32_t j=0;j<span->tiles;++j){
                            const uint32_t begin=n0+j*p.tile_n,n=std::min(p.tile_n,p.n-begin);
                            const auto* result=static_cast<const float*>(ys[j].contents);
                            for(uint32_t r=0;r<p.m;++r){
                                const auto* orig=result+size_t(r)*n;
                                for(uint32_t c=0;c<n;++c)if(!std::isfinite(orig[c])){err="Pixtral linear group nonfinite result";return false;}
                                std::memcpy(candidate.data()+size_t(r)*p.n+begin,orig,size_t(n)*4);
                            }
                        }
                        if(timing){timing->copy_ms+=pixtral_ms()-result0;timing->linear_tiles+=span->tiles;++timing->linear_groups;}
                        n0+=span->columns;
                    }
                }
                // Entire projection is transactional. No partial result escapes on error/stop.
                if(stopped&&stopped()){err="stopped";return false;}
                output.swap(candidate);return true;
            }
            for(uint32_t n0=0;n0<p.n;n0+=p.tile_n) {
                @autoreleasepool {
                    if(stopped&&stopped()){err="stopped";return false;}
                    const uint32_t n=std::min(p.tile_n,p.n-n0);
                    const size_t elems=size_t(n)*p.k;
                    if(gguf_type==30) {
                        const size_t bytes=elems*2;
                        const double read0=pixtral_ms();
                        if(!read(uint64_t(n0)*p.k*2,raw.data(),bytes,err))return false;
                        if(timing)timing->read_ms+=pixtral_ms()-read0;
                        const double expand0=pixtral_ms();
                        if(!nc_pixtral_expand_bf16_tile(std::span<const uint8_t>(raw.data(),bytes),
                             std::span<float>(static_cast<float*>(w.contents),elems)))return false;
                        if(timing)timing->expand_ms+=pixtral_ms()-expand0;
                    }else {
                        const double read0=pixtral_ms();
                        if(!read(uint64_t(n0)*p.k*4,w.contents,elems*4,err))return false;
                        if(timing)timing->read_ms+=pixtral_ms()-read0;
                    }
                    MPSMatrixDescriptor* wd=[MPSMatrixDescriptor matrixDescriptorWithRows:n columns:p.k
                        rowBytes:size_t(p.k)*4 dataType:MPSDataTypeFloat32];
                    MPSMatrixDescriptor* yd=[MPSMatrixDescriptor matrixDescriptorWithRows:p.m columns:n
                        rowBytes:size_t(n)*4 dataType:MPSDataTypeFloat32];
                    MPSMatrix* wm=[[MPSMatrix alloc] initWithBuffer:w descriptor:wd];
                    MPSMatrix* ym=[[MPSMatrix alloc] initWithBuffer:y descriptor:yd];
                    MPSMatrixMultiplication* mul=[[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES
                        resultRows:p.m resultColumns:n interiorColumns:p.k alpha:1.0 beta:0.0];
                    auto cb=[queue commandBuffer];
                    if(!cb||!mul||!am||!wm||!ym){err="Pixtral linear MPS dispatch setup failed";return false;}
                    [mul encodeToCommandBuffer:cb leftMatrix:am rightMatrix:wm resultMatrix:ym];
                    const double wait0=pixtral_ms();
                    [cb commit];[cb waitUntilCompleted];
                    if(timing){++timing->commands;timing->wait_ms+=pixtral_ms()-wait0;
                        if(cb.GPUStartTime>0&&cb.GPUEndTime>=cb.GPUStartTime){++timing->gpu_timestamps;timing->gpu_ms+=(cb.GPUEndTime-cb.GPUStartTime)*1000;}}
                    if(cb.status!=MTLCommandBufferStatusCompleted){err="Pixtral linear Metal command failed";return false;}
                    if(stopped&&stopped()){err="stopped";return false;}
                    const double result0=pixtral_ms();
                    const auto* result=static_cast<const float*>(y.contents);
                    for(uint32_t r=0;r<p.m;++r) {
                        auto* dest=candidate.data()+size_t(r)*p.n+n0;
                        const auto* orig=result+size_t(r)*n;
                        for(uint32_t c=0;c<n;++c)if(!std::isfinite(orig[c])){err="Pixtral linear nonfinite result";return false;}
                        std::memcpy(dest,orig,size_t(n)*4);
                    }
                    if(timing){timing->copy_ms+=pixtral_ms()-result0;++timing->linear_tiles;++timing->linear_groups;}
                }
            }
            output.swap(candidate);
            return true;
        }catch(const std::bad_alloc&){err="Pixtral linear host allocation failed";return false;}
    }
}
} // namespace

bool nc_pixtral_mps_linear(const NcPixtralSource& source,const std::string& name,
                          id<MTLDevice> dev,id<MTLCommandQueue> queue,
                          std::span<const float> input,uint32_t rows,uint32_t tile_rows,
                          uint64_t staging_budget,std::vector<float>& output,std::string& err,
                          const std::function<bool()>& stopped,NcPixtralTiming* timing,uint32_t group) {
    if(!source.ready()||!dev||!queue||queue.device!=dev){err="Pixtral linear needs validated source and matching device/queue";return false;}
    const auto* t=source.header().find(name);
    GgufTensorInfo flat;
    if(t && name=="v.patch_embd.weight") {flat=*t;flat.dims={588,2048};t=&flat;}
    NcPixtralLinearPlan p;
    if(!t||!nc_pixtral_linear_plan(*t,rows,tile_rows,staging_budget,p,err,group)){
        if(!t)err="missing Pixtral tensor "+name;return false;
    }
    auto read=[&](uint64_t off,void* dst,size_t bytes,std::string& read_err){return source.header().read_slice(name,off,dst,bytes,read_err);};
    return nc_pixtral_mps_linear_tiles(p,t->gguf_type,read,dev,queue,input,output,err,stopped,timing,group);
}
} // namespace strata::nemochonk
