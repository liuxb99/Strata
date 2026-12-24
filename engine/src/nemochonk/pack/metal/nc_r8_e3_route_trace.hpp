// R8-E3 isolated diagnostic receipt, no shader math or serving code.
// Raw active groups are validated against exact source-order spill rule.
#pragma once
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <optional>
namespace r8e3 {
constexpr unsigned Layers=28, Rows=8, Pairs=80;
struct Group{uint32_t expert,count,q[4];};
struct Raw{uint32_t idx[Pairs];float w[Pairs];Group groups[Pairs];uint32_t meta[4];};
static_assert(sizeof(Group)==24&&sizeof(Raw)==2576);
constexpr std::size_t TraceBytes=Layers*sizeof(Raw);
struct Stats{uint32_t distinct=0,groups=0;std::array<uint32_t,5> counts{};uint64_t logical_bytes=0,empty_tgs=0;double weight_min=4,weight_max=0;};
inline std::optional<Stats> validate(const Raw&r,uint32_t code1,uint32_t code2){
    auto block=[](uint32_t c)->uint32_t{return c==36?98u:c==37?110u:0u;};
    uint32_t b1=block(code1),b2=block(code2),U=r.meta[0];
    if(!b1||!b2||r.meta[1]||!U||U>Pairs)return {};
    std::array<int,512> latest;latest.fill(-1);
    std::array<Group,Pairs> expected{};
    std::array<bool,512> seen_row{};
    Stats s;
    double sum=0;
    for(unsigned q=0;q<Pairs;q++){
        if(q%10==0){seen_row.fill(false);sum=0;}
        auto e=r.idx[q];if(e>=512||seen_row[e]||!std::isfinite(r.w[q])||r.w[q]<0)return {};
        seen_row[e]=true;sum+=r.w[q];
        if(q%10==9){
            // Native rscale=3.16f, sum is clamped to 1e-20. Require
            // normalized rows for this diagnostic; pathological clamp rejects.
            if(std::abs(sum-3.16)>1e-4)return {};
            if(sum<s.weight_min)s.weight_min=sum;
            if(sum>s.weight_max)s.weight_max=sum;
        }
        int f=latest[e];
        if(f<0||expected[unsigned(f)].count==4){
            if(f<0)++s.distinct;
            latest[e]=int(s.groups);
            expected[s.groups++]={e,1,{q,0,0,0}};
        }else{auto&g=expected[unsigned(f)];g.q[g.count++]=q;}
    }
    if(s.groups!=U)return {};
    for(unsigned j=0;j<U;j++){
        const auto&a=expected[j];const auto&b=r.groups[j];
        if(a.expert!=b.expert||a.count!=b.count)return {};
        for(unsigned k=0;k<4;k++)if(a.q[k]!=b.q[k])return {};
        ++s.counts[a.count];
    }
    s.logical_bytes=uint64_t(U)*(4096u*768u/256u)*(b1+b2);
    s.empty_tgs=uint64_t(Pairs-U)*(256u+96u);
    return s;
}
} // namespace r8e3
