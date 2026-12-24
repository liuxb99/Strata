// Isolated native MPS microbenchmark: mmproj only, no Nano main model or server.
// It exercises the exact encoder using caller-owned image and output directory.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "nc_pixtral_forward.hpp"
#include <fstream>
#include <chrono>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <csignal>
using namespace strata::nemochonk;
static volatile sig_atomic_t stopped=0;
static void stop(int){stopped=1;}
static bool safe(uint64_t baseline_swap) {
    int pressure=0;size_t n=sizeof(pressure);
    if(sysctlbyname("kern.memorystatus_vm_pressure_level",&pressure,&n,nullptr,0)||pressure!=1)return false;
    vm_statistics64_data_t stat{};mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    const auto host=mach_host_self();
    const auto rc=host_statistics64(host,HOST_VM_INFO64,reinterpret_cast<host_info64_t>(&stat),&count);
    mach_port_deallocate(mach_task_self(),host);
    return rc==KERN_SUCCESS && stat.swapouts==baseline_swap;
}
static bool sample(uint64_t& swap) {
    vm_statistics64_data_t stat{};mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    const auto host=mach_host_self();
    const auto rc=host_statistics64(host,HOST_VM_INFO64,reinterpret_cast<host_info64_t>(&stat),&count);
    mach_port_deallocate(mach_task_self(),host);
    if(rc!=KERN_SUCCESS)return false;
    swap=stat.swapouts;return true;
}
int main(int argc,char** argv) {
    if(argc!=4){fprintf(stderr,"usage: bench_nc_pixtral_mps MMPROJ IMAGE OUTBF16\n");return 2;}
    signal(SIGTERM,stop);signal(SIGINT,stop);
    @autoreleasepool {
        uint64_t swap=0;
        if(!sample(swap)||!safe(swap)){fprintf(stderr,"BLOCKED pressure or counters unavailable\n");return 3;}
        NcPixtralSource source;std::string err;
        if(!source.open_header(argv[1],err)){fprintf(stderr,"source error: %s\n",err.c_str());return 4;}
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();id<MTLCommandQueue> queue=[dev newCommandQueue];
        if(!dev||!queue)return 5;
        const uint64_t budget=2ull<<30;
        auto t=std::chrono::steady_clock::now();
        std::vector<uint16_t> rows;NcPixtralGeometry g;
        auto checked=t;
        bool unsafe=false;
        auto cancel=[&](){
            if(stopped||unsafe)return true;
            const auto now=std::chrono::steady_clock::now();
            if(now-checked>=std::chrono::seconds(1)){unsafe=!safe(swap);checked=now;}
            return unsafe;
        };
        if(!nc_pixtral_mps_encode_file(source,argv[2],dev,queue,budget,rows,g,err,cancel)){
            fprintf(stderr,"BENCH_ABORT %s\n",err.c_str());return 6;
        }
        if(cancel()||!safe(swap)){fprintf(stderr,"BENCH_ABORT post-fence safety\n");return 6;}
        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        std::ofstream out(argv[3],std::ios::binary|std::ios::out);
        if(!out.write(reinterpret_cast<const char*>(rows.data()),rows.size()*2)||!out.flush())return 7;
        printf("BENCH_PASS shape=%dx%d patches=%u embeddings=%u bytes=%zu wall_s=%.6f allocation_after=%llu swapout_delta=0\n",
               g.width,g.height,g.patch_count,g.image_embeddings,rows.size()*2,elapsed,(unsigned long long)dev.currentAllocatedSize);
        return 0;
    }
}
