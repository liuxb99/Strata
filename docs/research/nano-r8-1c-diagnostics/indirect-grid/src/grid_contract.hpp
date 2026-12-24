#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <vector>
namespace grid {
struct Group {uint32_t expert,count;std::array<uint32_t,4> q;};
struct Args {uint32_t x,y,z;};
static_assert(sizeof(Args)==12);
struct Stage {uint32_t rows,R,share_rows;};
constexpr Stage actual[2]={{4096,4,4096},{768,2,3072}};
struct Plan {uint32_t per,routed,shared,total; Args indirect;};
constexpr uint32_t ceildiv(uint32_t n,uint32_t d){return n/d+uint32_t(n%d!=0);}
inline std::optional<Plan> plan(uint32_t T,uint32_t U,Stage s,bool error){
    // Strict actual row shapes, prohibit zero/overflowed grid dimensions;
    // error path has ONE inert TG, then sticky error prevents publication.
    if(T<1||T>8||U>T*10||error||U==0||!((s.rows==4096&&s.R==4&&s.share_rows<=4096)||(s.rows==768&&s.R==2&&s.share_rows<=3072)))return {};
    uint32_t per=s.rows/(4*s.R),shared=ceildiv(s.share_rows,8);
    uint32_t routed=U*per,total=routed+shared;
    return Plan{per,routed,shared,total,{total,1,1}};
}
constexpr Args inert_error{1,1,1};
inline bool valid(std::span<const uint32_t> idx,std::span<const Group> groups,uint32_t T){
    if(T<1||T>8||idx.size()!=T*10||groups.empty()||groups.size()>idx.size())return false;
    std::array<bool,80> seen{};
    std::array<uint32_t,512> counts{},parts{};
    for(auto e:idx){if(e>=512)return false;counts[e]++;}
    for(auto& g:groups){
        if(g.expert>=512||g.count<1||g.count>4)return false;
        parts[g.expert]++;
        for(uint32_t c=0;c<g.count;c++){
            const uint32_t q=g.q[c];
            if(q>=idx.size()||seen[q]||idx[q]!=g.expert)return false;
            seen[q]=true;
        }
    }
    for(std::size_t i=0;i<idx.size();i++)if(!seen[i])return false;
    // Preserve exactly canonical original spill packing, not arbitrary
    // regrouping that might change arithmetic or physical read count.
    for(std::size_t e=0;e<512;e++)if(parts[e]!=ceildiv(counts[e],4))return false;
    std::array<int,512> slot{};slot.fill(-1);
    std::vector<Group> expected;
    for(uint32_t q=0;q<idx.size();q++){
        uint32_t e=idx[q];int f=slot[e];
        if(f<0||expected[std::size_t(f)].count==4){slot[e]=int(expected.size());expected.push_back({e,1,{q,0,0,0}});}
        else {auto& g=expected[std::size_t(f)];g.q[g.count++]=q;}
    }
    if(expected.size()!=groups.size())return false;
    for(std::size_t i=0;i<groups.size();++i)
        if(expected[i].expert!=groups[i].expert||expected[i].count!=groups[i].count||expected[i].q!=groups[i].q)return false;
    return true;
}
enum class Kind {Routed,Shared,Inert};
struct Mapping {Kind kind;uint32_t group,row,count;bool operator==(const Mapping&)const=default;};
inline Mapping map(uint32_t tg,uint32_t simd,Plan p,Stage s,bool error=false){
    if(error||simd>=4||!p.per||!p.routed||p.routed%p.per||p.routed/p.per>80)return {Kind::Inert,0,0,0};
    auto canonical=plan(8,p.routed/p.per,s,false);
    if(!canonical||p.per!=canonical->per||p.routed!=canonical->routed||p.shared!=canonical->shared||
       p.total!=canonical->total||p.indirect.x!=p.total||p.indirect.y!=1||p.indirect.z!=1||tg>=p.total)
       return {Kind::Inert,0,0,0};
    if(tg>=p.routed){
        const uint32_t row=((tg-p.routed)*4+simd)*2;
        if(row>=s.share_rows)return {Kind::Inert,0,0,0};
        return {Kind::Shared,0,row,s.share_rows-row>=2?2u:1u};
    }
    const uint32_t g=tg/p.per;
    const uint32_t row=((tg-g*p.per)*4+simd)*s.R;
    return {Kind::Routed,g,row,s.R};
}
} // namespace grid
