// Native Metal/MPS tiled projection, isolated from the existing text metallib.
// The upstream Metal text graph's MPS path establishes the row-major/transposed-W convention.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "nc_pixtral_linear.hpp"
#include <new>

namespace strata::nemochonk {
bool nc_pixtral_mps_linear(const NcPixtralSource& source,const std::string& name,
                          id<MTLDevice> dev,id<MTLCommandQueue> queue,
                          std::span<const float> input,uint32_t rows,uint32_t tile_rows,
                          uint64_t staging_budget,std::vector<float>& output,std::string& err,
                          const std::function<bool()>& stopped,NcPixtralTiming* timing) {
    if(!source.ready()||!dev||!queue||queue.device!=dev){err="Pixtral linear needs validated source and matching device/queue";return false;}
    const auto* t=source.header().find(name);
    GgufTensorInfo flat;
    if(t && name=="v.patch_embd.weight") {flat=*t;flat.dims={588,2048};t=&flat;}
    NcPixtralLinearPlan p;
    if(!t||!nc_pixtral_linear_plan(*t,rows,tile_rows,staging_budget,p,err)){
        if(!t)err="missing Pixtral tensor "+name;
        return false;
    }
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
            for(uint32_t n0=0;n0<p.n;n0+=p.tile_n) {
                @autoreleasepool {
                    if(stopped&&stopped()){err="stopped";return false;}
                    const uint32_t n=std::min(p.tile_n,p.n-n0);
                    const size_t elems=size_t(n)*p.k;
                    if(t->gguf_type==30) {
                        const size_t bytes=elems*2;
                        const double read0=pixtral_ms();
                        if(!source.header().read_slice(name,uint64_t(n0)*p.k*2,raw.data(),bytes,err))return false;
                        if(timing)timing->read_ms+=pixtral_ms()-read0;
                        const double expand0=pixtral_ms();
                        if(!nc_pixtral_expand_bf16_tile(std::span<const uint8_t>(raw.data(),bytes),
                             std::span<float>(static_cast<float*>(w.contents),elems)))return false;
                        if(timing)timing->expand_ms+=pixtral_ms()-expand0;
                    }else {
                        const double read0=pixtral_ms();
                        if(!source.header().read_slice(name,uint64_t(n0)*p.k*4,w.contents,elems*4,err))return false;
                        if(timing)timing->read_ms+=pixtral_ms()-read0;
                    }
                    auto* schedule=timing?timing->schedule:nullptr;
                    const double encode0=schedule?pixtral_ms()*0.001:0.0;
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
                    [cb commit];
                    const double committed=schedule?pixtral_ms()*0.001:0.0;
                    [cb waitUntilCompleted];
                    if(timing&&!schedule){++timing->commands;timing->wait_ms+=pixtral_ms()-wait0;
                        if(cb.GPUStartTime>0&&cb.GPUEndTime>=cb.GPUStartTime){++timing->gpu_timestamps;timing->gpu_ms+=(cb.GPUEndTime-cb.GPUStartTime)*1000;}}
                    else if(timing){
                        const double wait1=pixtral_ms(),gb=cb.GPUStartTime,ge=cb.GPUEndTime;
                        ++timing->commands;timing->wait_ms+=wait1-wait0;
                        if(gb>0&&ge>=gb){++timing->gpu_timestamps;timing->gpu_ms+=(ge-gb)*1000;}
                        if(schedule)schedule->add({0,VisionCBStage::Linear,encode0,wait0*0.001,committed,wait1*0.001,gb,ge,unsigned(cb.status)});
                    }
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
                    if(timing)timing->copy_ms+=pixtral_ms()-result0;
                }
            }
            output.swap(candidate);
            return true;
        }catch(const std::bad_alloc&){err="Pixtral linear host allocation failed";return false;}
    }
}
} // namespace strata::nemochonk
