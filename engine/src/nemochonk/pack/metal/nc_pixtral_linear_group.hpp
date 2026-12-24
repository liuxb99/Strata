// Bounded linear tile group host contract. Independent from attention grouping.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
namespace strata::nemochonk {
constexpr uint64_t pixtral_linear_workspace_reserve_per_extra=64ull<<20;
inline bool nc_pixtral_linear_group_config(const char* raw,uint32_t& group,std::string& err){
    group=1;if(!raw)return true;auto v=std::string_view(raw);
    if(v=="1")return true;
    if(v=="2")group=2;else if(v=="4")group=4;else if(v=="8")group=8;
    else{err="NC_PIXTRAL_GPU_LINEAR_GROUP requires 1, 2, 4 or 8";return false;}
    return true;
}
inline bool nc_pixtral_linear_group_from_env(uint32_t& group,std::string& err){return nc_pixtral_linear_group_config(std::getenv("NC_PIXTRAL_GPU_LINEAR_GROUP"),group,err);}
struct NcPixtralLinearGroupPlan {uint32_t tiles,slots,commands;uint64_t extra_bytes,workspace_reserve;};
inline std::optional<NcPixtralLinearGroupPlan> nc_pixtral_linear_group_plan(uint32_t m,uint32_t k,uint32_t n,uint32_t tile,uint32_t group){
    if(!m||m>12100||!k||k>8192||!n||n>8192||!tile||tile>256||(group!=1&&group!=2&&group!=4&&group!=8))return {};
    tile=std::min(n,tile);const uint32_t tiles=(n+tile-1)/tile,slots=std::min(tiles,group);
    return NcPixtralLinearGroupPlan{tiles,slots,(tiles+group-1)/group,
        uint64_t(slots-1)*tile*(uint64_t(k)+m)*4,uint64_t(slots-1)*pixtral_linear_workspace_reserve_per_extra};
}
struct NcPixtralLinearGroupSpan {uint32_t first,columns,tiles;};
inline std::optional<NcPixtralLinearGroupSpan> nc_pixtral_linear_group_span(uint32_t n,uint32_t tile,uint32_t group,uint32_t first){
    if(!nc_pixtral_linear_group_plan(1,1,n,tile,group))return {};
    tile=std::min(n,tile);if(first>=n||first%(tile*group))return {};
    auto cols=std::min(n-first,tile*group);return NcPixtralLinearGroupSpan{first,cols,(cols+tile-1)/tile};
}
inline bool nc_pixtral_linear_group_publish(bool completed,bool cancelled,bool finite){return completed&&!cancelled&&finite;}
}
