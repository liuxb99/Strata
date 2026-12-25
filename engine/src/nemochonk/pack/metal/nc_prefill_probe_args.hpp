// Standalone allocation probe argument contract; no model access/serving.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
namespace ncprefill {
using ProbeMap=std::map<std::string,std::string>;
inline bool safe_probe_path(std::string_view s){
 return !s.empty()&&s.front()=='/'&&s.find_first_of("\r\n\t")==std::string_view::npos;
}
struct ProbeArgs {unsigned banks; std::string model,metallib,spec;};
inline std::optional<std::string> probe_second_shard(std::string_view first){
 constexpr std::string_view suffix="-00001-of-00002.gguf";
 if(!safe_probe_path(first)||!first.ends_with(suffix))return {};
 return std::string(first.substr(0,first.size()-suffix.size()))+"-00002-of-00002.gguf";
}
constexpr uint64_t kProbeShard1Bytes=44928319200ull;
constexpr uint64_t kProbeShard2Bytes=8454223264ull;
constexpr uint64_t kProbeDmtpBytes=1075544064ull;
inline std::optional<ProbeArgs> parse_probe(const std::vector<std::string>& args){
 // Reject every other flag, duplicate key, missing value, alternative phase.
 if(args.size()!=16)return {};
 ProbeMap m;
 for(size_t i=0;i<args.size();i+=2)
    if(!m.emplace(args[i],args[i+1]).second)return {};
 if(m.size()!=8||!m.count("--p1-static-probe")||!m.count("--model")||
    !m.count("--metallib")||!m.count("--spec-pack")||m.find("--ctx")==m.end()||
    m.find("--kv")==m.end()||m.find("--slot-cap-gib")==m.end()||m.find("--draft-k")==m.end())return {};
 const auto p=m.at("--p1-static-probe");
 if((p!="1"&&p!="2"&&p!="4")||m.at("--ctx")!="262144"||m.at("--kv")!="q4_0"||
    m.at("--slot-cap-gib")!="85"||m.at("--draft-k")!="1")return {};
 for(auto k:{"--model","--metallib","--spec-pack"})if(!safe_probe_path(m.at(k)))return {};
 if(!probe_second_shard(m.at("--model"))||!std::string_view(m.at("--spec-pack")).ends_with(".strata"))return {};
 return ProbeArgs{unsigned(p[0]-'0'),m.at("--model"),m.at("--metallib"),m.at("--spec-pack")};
}
inline bool probe_environment(const ProbeMap& nc){
 const ProbeMap required{{"NC_MAP_RO","1"},{"NC_REPACK","0"},{"NC_TMAX","2048"},
  {"NC_MXFP4_EXACT_CHUNKS","1"},{"NC_MXFP4_TRUNK_SRC_RELEASE","1"},{"NC_MXFP4_RESIDENCY_AUDIT","1"}};
 for(const auto& [k,v]:required){auto it=nc.find(k);if(it==nc.end()||it->second!=v)return false;}
 auto m=nc.find("NC_MXFP4_METAL_SOURCE");
 if(m==nc.end()||!safe_probe_path(m->second))return false;
 for(const auto& [k,v]:nc){
    if(required.count(k)||k=="NC_MXFP4_METAL_SOURCE")continue;
    if(k=="NC_DMTP_HISTORY_ROWS"&&v=="8")continue;
    // No inherited research flags, debug overrides, force modes or alternate geometry.
    return false;
 }
 return true;
}
}
