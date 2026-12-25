// Isolated local test-only entry. No public service flag, listener or auth changes.
#pragma once
#include "nc_prefill_probe_args.hpp"
namespace ncprefill {
struct ActiveProbeArgs {
 ProbeArgs files;
 std::string mmproj;
};
inline constexpr uint64_t kActiveMmprojBytes=1827190720ull;
inline std::optional<ActiveProbeArgs> parse_active_probe(const std::vector<std::string>& args){
 if(args.size()!=20)return {};
 ProbeMap m;
 for(size_t i=0;i<args.size();i+=2)if(!m.emplace(args[i],args[i+1]).second)return {};
 for(auto k:{"--p1-active-probe","--model","--metallib","--spec-pack","--mmproj","--ctx","--kv","--slot-cap-gib","--draft-k","--vision-budget-mib"})
    if(!m.count(k))return {};
 if(m.at("--vision-budget-mib")!="2048"||!safe_probe_path(m.at("--mmproj"))||
    !std::string_view(m.at("--mmproj")).ends_with(".gguf"))return {};
 std::vector<std::string> base{"--p1-static-probe",m.at("--p1-active-probe")};
 for(auto k:{"--model","--metallib","--spec-pack","--ctx","--kv","--slot-cap-gib","--draft-k"}){
   base.emplace_back(k);base.emplace_back(m.at(k));
 }
 auto a=parse_probe(base);if(!a)return {};
 return ActiveProbeArgs{*a,m.at("--mmproj")};
}
inline bool active_probe_environment(ProbeMap nc){
 const ProbeMap extra{{"NC_RID_GPU_TRACE","1"},{"NC_VISION_BACKEND","cpu"},{"NC_VISION_CPU_STAGE","1"},{"NC_VISION_CPU_THREADS","4"}};
 for(const auto& [k,v]:extra){auto it=nc.find(k);if(it==nc.end()||it->second!=v)return false;nc.erase(it);}
 return probe_environment(nc);
}
// A final text chunk has the last shifted-DMTP pair still pending. Cancellation
// must not advertise the nonfinal "all pairs consumed" resume state. Discard the
// prefix and draft cache eligibility; next request must rebuild from position0.
inline bool final_stop_uses_private_chunk(uint32_t rows){return rows>=1&&rows<=16;}
inline bool final_text_stop_invalidates(bool active,bool last,bool image,bool consumed){
 return active&&last&&!image&&consumed;
}
}
