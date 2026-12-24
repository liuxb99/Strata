// Host contract for opt-in grouped attention command buffers (no GPU dependency).
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <cstdlib>
namespace strata::nemochonk {
constexpr uint32_t pixtral_attn_tile=128,pixtral_attn_hd=128;
constexpr uint64_t pixtral_group_workspace_per_extra_tile=64ull<<20;
inline bool nc_pixtral_group_config(const char* group,const char* gpu,uint32_t& value,std::string& err){
    value=1;
    if(!group)return true;
    auto g=std::string_view(group);
    if(g=="1")return true;
    if(g=="2")value=2;else if(g=="4")value=4;else if(g=="8")value=8;
    else{err="NC_PIXTRAL_GPU_TILE_GROUP requires 1, 2, 4 or 8";return false;}
    if(!gpu||std::string_view(gpu)!="1"){err="NC_PIXTRAL_GPU_TILE_GROUP > 1 requires NC_PIXTRAL_GPU_SOFTMAX=1";return false;}
    return true;
}
inline bool nc_pixtral_group_from_env(uint32_t& value,std::string& err){
    return nc_pixtral_group_config(std::getenv("NC_PIXTRAL_GPU_TILE_GROUP"),std::getenv("NC_PIXTRAL_GPU_SOFTMAX"),value,err);
}
struct NcPixtralTileGroupPlan {
    uint32_t tile_count, max_tiles, max_rows, commands_per_head;
    uint64_t score_bytes,output_bytes,extra_output_bytes,extra_workspace_reserve;
};
inline std::optional<NcPixtralTileGroupPlan> nc_pixtral_tile_group_plan(uint32_t n,uint32_t group){
    if(!n||n>12100||(group!=1&&group!=2&&group!=4&&group!=8))return {};
    const auto tiles=(n+pixtral_attn_tile-1)/pixtral_attn_tile;
    const auto max_tiles=std::min(tiles,group),max_rows=std::min(n,max_tiles*pixtral_attn_tile);
    const uint64_t one_output=uint64_t(std::min(n,pixtral_attn_tile))*pixtral_attn_hd*4;
    const uint64_t output=uint64_t(max_rows)*pixtral_attn_hd*4;
    return NcPixtralTileGroupPlan{tiles,max_tiles,max_rows,(tiles+group-1)/group,
        uint64_t(std::min(n,pixtral_attn_tile))*n*4,output,output-one_output,
        uint64_t(max_tiles-1)*pixtral_group_workspace_per_extra_tile};
}
struct NcPixtralTileGroupSpan { uint32_t first,rows,tiles; };
inline std::optional<NcPixtralTileGroupSpan> nc_pixtral_tile_group_span(uint32_t n,uint32_t group,uint32_t p){
    if(!nc_pixtral_tile_group_plan(n,group)||p>=n||p%(group*pixtral_attn_tile))return {};
    uint32_t rows=std::min(n-p,group*pixtral_attn_tile);
    return NcPixtralTileGroupSpan{p,rows,(rows+pixtral_attn_tile-1)/pixtral_attn_tile};
}
// Fault is sticky over a single submitted group; no output may be copied until
// terminal successful fence, no fault, and not cancelled. This is not a timeout.
enum class NcPixtralGroupOutcome { Publish, Cancelled, Error };
inline NcPixtralGroupOutcome nc_pixtral_group_outcome(bool fence_ok,uint32_t fault,bool cancelled){
    if(!fence_ok||fault)return NcPixtralGroupOutcome::Error;
    return cancelled?NcPixtralGroupOutcome::Cancelled:NcPixtralGroupOutcome::Publish;
}
}
