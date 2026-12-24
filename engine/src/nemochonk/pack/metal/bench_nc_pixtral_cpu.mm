// Isolated CPU Pixtral mmproj-only benchmark. No MTLDevice creation, no model
// engine, API or server. Explicit execute flag and original pressure guard.
#import <Foundation/Foundation.h>
#include "nc_pixtral_forward.hpp"
#include <chrono>
#include <sys/sysctl.h>
#include <sys/resource.h>
#include <mach/mach.h>
#include <csignal>
#include <charconv>
#include <fcntl.h>
#include <unistd.h>
using namespace strata::nemochonk;
static volatile sig_atomic_t stopped=0;
static void stop(int){stopped=1;}
static bool sample(uint64_t& swap,uint64_t& footprint){
    int pressure=0;size_t n=sizeof(pressure);
    if(sysctlbyname("kern.memorystatus_vm_pressure_level",&pressure,&n,nullptr,0)||pressure!=1)return false;
    vm_statistics64_data_t stat{};mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    const auto host=mach_host_self();
    const auto rc=host_statistics64(host,HOST_VM_INFO64,reinterpret_cast<host_info64_t>(&stat),&count);
    mach_port_deallocate(mach_task_self(),host);
    if(rc!=KERN_SUCCESS)return false;
    task_vm_info_data_t task{};mach_msg_type_number_t tc=TASK_VM_INFO_COUNT;
    if(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&task),&tc)!=KERN_SUCCESS)return false;
    swap=stat.swapouts;footprint=task.phys_footprint;return true;
}
int main(int argc,char**argv){
    if(argc!=6||std::string_view(argv[1])!="--execute"){
        fprintf(stderr,"usage: bench_nc_pixtral_cpu --execute MMPROJ IMAGE OUTBF16 THREADS(1/2/4)\n");return 2;
    }
    unsigned workers=0;const char* end=argv[5]+strlen(argv[5]);const auto q=std::from_chars(argv[5],end,workers);
    if(q.ec!=std::errc{}||q.ptr!=end||(workers!=1&&workers!=2&&workers!=4))return 2;
    signal(SIGTERM,stop);signal(SIGINT,stop);
    @autoreleasepool {
        uint64_t baseline=0,footprint=0,peak=0;
        if(!sample(baseline,footprint)){fprintf(stderr,"BLOCKED unsafe pressure or counters\n");return 3;}
        peak=footprint;NcPixtralSource source;std::string err;
        if(!source.open_header(argv[2],err)){fprintf(stderr,"source error: %s\n",err.c_str());return 4;}
        const uint64_t budget=2ull<<30;
        std::vector<uint16_t> rows;NcPixtralGeometry g;const auto t=std::chrono::steady_clock::now();auto checked=t;
        bool unsafe=false;
        auto cancel=[&](){
            if(stopped||unsafe)return true;
            const auto now=std::chrono::steady_clock::now();
            if(now-checked>=std::chrono::seconds(1)){
                uint64_t swap=0,physical=0;unsafe=!sample(swap,physical)||swap!=baseline;
                peak=std::max(peak,physical);checked=now;
            }
            return unsafe;
        };
        if(!nc_pixtral_cpu_encode_file(source,argv[3],budget,workers,rows,g,err,cancel)){
            fprintf(stderr,"BENCH_ABORT %s\n",err.c_str());return 6;
        }
        uint64_t swap=0,physical=0;
        if(cancel()||!sample(swap,physical)||swap!=baseline){fprintf(stderr,"BENCH_ABORT post CPU completion safety\n");return 6;}
        peak=std::max(peak,physical);
        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        rusage ru{};if(getrusage(RUSAGE_SELF,&ru)!=0)return 7;
        const int fd=open(argv[4],O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);if(fd<0)return 7;
        const auto* data=reinterpret_cast<const char*>(rows.data());size_t left=rows.size()*2;
        bool ok=true;while(left){const ssize_t n=write(fd,data,left);if(n<0&&errno==EINTR)continue;if(n<=0){ok=false;break;}data+=n;left-=size_t(n);}
        if(close(fd)!=0||!ok)return 7;
        printf("BENCH_PASS backend=cpu weight=%s workers=%u shape=%dx%d patches=%u embeddings=%u bytes=%zu wall_s=%.6f phys_peak_sampled=%llu rss_peak=%llu swapout_delta=0\n",
               source.q8()?"q8_0":"bf16",workers,g.width,g.height,g.patch_count,g.image_embeddings,rows.size()*2,elapsed,(unsigned long long)peak,(unsigned long long)ru.ru_maxrss);
        return 0;
    }
}
