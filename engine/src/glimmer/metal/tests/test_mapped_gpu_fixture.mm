// Independent tiny synthetic fixture, compiled against exact V3 MetalCtx.
// No model engine, tokenizer, serving or actual model file inputs.
#include "glimmer_gguf.hpp"
#include "metal/glimmer_mapped_view.h"
#include "metal/glimmer_metal_ctx.h"
#include <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <fstream>
#include <iostream>
#include <array>
#include <memory>
#include <cstring>
#include <unistd.h>
using namespace strata::glimmer;
using namespace strata::glimmer::metal;
constexpr size_t payload=64*128*4;
static const char* expected="d5efccb975227e4aa4f10017275fdf21407df85f451fc6f72616f390b67a6fa1";
static void need(bool v,const char* why){if(!v)throw std::runtime_error(why);}
static std::string file_sha(const char* name) {
    std::ifstream in(name,std::ios::binary|std::ios::ate);
    need(bool(in)&&in.tellg()>0&&in.tellg()<1024*1024,"synthetic file size");
    std::vector<uint8_t> bytes(static_cast<size_t>(in.tellg()));in.seekg(0);
    need(bool(in.read(reinterpret_cast<char*>(bytes.data()),bytes.size())),"file read");
    unsigned char out[CC_SHA256_DIGEST_LENGTH];CC_SHA256(bytes.data(),static_cast<CC_LONG>(bytes.size()),out);
    static const char* digits="0123456789abcdef";std::string hex;
    for(auto b:out){hex+=digits[b>>4];hex+=digits[b&15];}return hex;
}
static void verify_ro(const void* p,size_t len) {
    mach_vm_address_t addr=reinterpret_cast<mach_vm_address_t>(p);mach_vm_size_t size=0;
    vm_region_basic_info_data_64_t info{};mach_msg_type_number_t count=VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object=MACH_PORT_NULL;
    const auto k=mach_vm_region(mach_task_self(),&addr,&size,VM_REGION_BASIC_INFO_64,
                               reinterpret_cast<vm_region_info_t>(&info),&count,&object);
    if(object!=MACH_PORT_NULL)mach_port_deallocate(mach_task_self(),object);
    const auto start=reinterpret_cast<mach_vm_address_t>(p);
    need(k==KERN_SUCCESS&&addr<=start&&size>=len&&start-addr<=size-len,"VM span");
    need((info.protection&VM_PROT_READ)&&!(info.protection&VM_PROT_WRITE),"mapping not read-only");
    std::cout<<"VM_READ_ONLY protection="<<info.protection<<" max_protection="<<info.max_protection<<"\n";
}
static void gpu_copy(MetalCtx& ctx,const MetalBuf& src,const MetalBuf& dest) {
    auto cb=ctx.command_buffer();id<MTLBlitCommandEncoder> blit=[cb blitCommandEncoder];
    need(blit!=nil,"blit create");
    [blit copyFromBuffer:MetalCtx::as_buf(src) sourceOffset:src.offset
                toBuffer:MetalCtx::as_buf(dest) destinationOffset:0 size:payload];
    [blit endEncoding];ctx.commit_and_wait();
    need(cb.status==MTLCommandBufferStatusCompleted,"GPU fence not completed");
}
int main(int argc,char** argv) {
    if(argc!=1){std::cerr<<"no arguments supported\n";return 2;}
    try {
        need(std::string(std::getenv("HOME")?std::getenv("HOME"):"")==FIXTURE_HOME,"private HOME required");
        const char* path=FIXTURE_PATH;
        need(file_sha(path)==expected,"known synthetic fixture digest mismatch");
        std::weak_ptr<GgufReader> weak;
        bool mapped=false;
        @autoreleasepool {
            auto gm=std::make_shared<GgufReader>(GgufReader::open(path,true,true));
            weak=gm;const auto& sh=gm->shard(0);auto* ti=gm->find_tensor("toy.weight");
            need(ti&&ti->dims.size()==2&&ti->dims[0]==64&&ti->dims[1]==128&&ti->qtype==0,
                 "fixture tensor shape");
            need(sh.sealed_identity_valid()&&gm->tensor_in_bounds(*ti,0),"held fixture identity");
            std::vector<uint8_t> bytes;gm->read_tensor_bytes("toy.weight",bytes);
            need(bytes.size()==payload,"payload size");
            for(size_t i=0;i<payload;++i)need(bytes[i]==i%251,"known payload bytes");
            const size_t page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
            MetalCtx ctx;MappedTensorSpan span;
            need(mapped_tensor_span(sh.file_size(),sh.data_start()+ti->offset,payload,page,
                 static_cast<size_t>(ctx.device().maxBufferLength),span)&&span.offset>0,"nonzero suboffset");
            const auto* start=sh.mapped_base()+span.begin;verify_ro(start,span.length);
            auto view=ctx.register_readonly_view(start,span.length,span.offset,payload,gm);
            mapped=view.valid();
            if(mapped) {
                need(view.offset==span.offset&&view.cpu_ptr==start+span.offset&&
                     ctx.mapped_matrices()==1&&ctx.mapped_payload_bytes()==payload&&
                     ctx.mapped_registered_bytes()==span.length,"native view receipt");
                need(!ctx.register_readonly_view(start,span.length,span.offset,payload,gm).valid(),"overlap accepted");
                need(!ctx.register_readonly_view(start,span.length,span.length-32,64,gm).valid(),"OOB accepted");
                MappedTensorSpan bad;
                need(!mapped_tensor_span(sh.file_size()-1,sh.file_size()-page,32,page,span.length,bad),"tail accepted");
                bool denied=false;try{ctx.free_buf(view);}catch(...){denied=true;}
                need(denied&&view.valid(),"early free not refused");
                // Do not write to input mapping; the GPU blit only reads it.
                auto out=ctx.alloc_shared(payload,true);
                gm.reset();need(!weak.expired(),"mapping owner released before GPU fence");
                gpu_copy(ctx,view,out);
                need(std::memcmp(out.cpu_ptr,bytes.data(),payload)==0,"GPU mapped byte mismatch");
                need(!weak.expired(),"mapping owner released while live");
                ctx.free_buf(out);
                std::cout<<"MAPPED_GPU_READBACK_PASS offset="<<span.offset<<" payload="<<payload
                         <<" registered="<<span.length<<" overlap/OOB/tail/early-free refused\n";
            } else {
                std::cerr<<"DRIVER_REJECTED_READONLY_VIEW; no mapped GPU claim\n";
                gm.reset();
            }
            // Real fallback copy A/B using the same owned source bytes.
            auto copy=ctx.upload_shared(bytes.data(),bytes.size());auto out=ctx.alloc_shared(payload,true);
            gpu_copy(ctx,copy,out);need(std::memcmp(out.cpu_ptr,bytes.data(),payload)==0,"GPU copy fallback mismatch");
            ctx.free_buf(out);ctx.free_buf(copy);std::cout<<"OWNED_COPY_FALLBACK_GPU_READBACK_PASS\n";
        }
        need(weak.expired(),"mapped owner retained after fenced context teardown");
        need(file_sha(path)==expected,"original synthetic fixture changed");
        std::cout<<"FENCED_OWNER_RELEASE_AND_SOURCE_SHA_UNCHANGED_PASS\n";
        return mapped?0:3;
    } catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
