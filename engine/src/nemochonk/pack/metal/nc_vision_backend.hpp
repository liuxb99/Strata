#pragma once
#include <string>
#include <string_view>
namespace ncslot {
struct VisionBackendConfig { bool cpu=false; unsigned threads=0; };
inline bool vision_backend_config(const char* backend,const char* threads,bool vision,bool q8,VisionBackendConfig& out,std::string& err) {
    VisionBackendConfig candidate;
    if(backend){
        const std::string_view b(backend);
        if(b=="cpu")candidate.cpu=true;
        else if(b!="mps"){err="NC_VISION_BACKEND must be cpu or mps";return false;}
    }
    if(candidate.cpu){
        if(!vision){err="CPU vision requires a validated mmproj and explicit vision budget";return false;}
        const std::string_view n=threads?threads:"2";
        if(n!="1"&&n!="2"&&n!="4"){err="NC_VISION_CPU_THREADS must be 1, 2 or 4";return false;}
        candidate.threads=unsigned(n[0]-'0');
    }else{
        if(threads){err="NC_VISION_CPU_THREADS requires CPU vision";return false;}
        if(q8){err="Q8_0 vision companion requires CPU backend; no GPU fallback";return false;}
    }
    out=candidate;return true;
}
} // namespace ncslot
