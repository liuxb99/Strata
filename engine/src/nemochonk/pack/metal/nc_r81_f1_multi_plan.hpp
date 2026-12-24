// R81-F1 dedicated Q8 multi GEMV selection contract, no arithmetic changes.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <span>
namespace r81f1 {
struct Job {uint64_t weight_offset;uint32_t rows,K,code,xsel,yoff,ldy,act;};
struct Buffers {uint64_t weight,x0,x1,y,x0off,yoff;uint32_t ldx0,ldx1;bool y_alias;};
struct Plan {uint32_t tiles;std::array<uint32_t,6> tile0;};
inline std::optional<Plan> plan(std::span<const Job> jobs,uint32_t M,const Buffers& b){
    if(jobs.empty()||jobs.size()>6||M<1||M>8||b.y_alias||b.x0off>b.x0||b.yoff>b.y||b.x0off%16||b.yoff%4)return {};
    Plan p{};
    // Bound dimensions to actual family sizes, retain all valid row tails.
    // The native ABI uses 32-bit tile indices. All arithmetic here is checked
    // in 64-bit under bounded rows/K/stride before converting to uint32.
    for(unsigned i=0;i<jobs.size();i++){
        auto j=jobs[i];
        if(j.code!=40||j.act||j.xsel>1||!j.rows||j.rows>262144||!j.K||j.K>65536||j.K%256||j.ldy<j.rows)return {};
        uint64_t rb=uint64_t(j.K)/32*34,wb=rb*j.rows;
        if(j.weight_offset>b.weight||wb>b.weight-j.weight_offset||j.weight_offset%2)return {};
        uint64_t ld=j.xsel?b.ldx1:b.ldx0,xcap=j.xsel?b.x1:b.x0-b.x0off;
        if(ld<j.K||ld%4||4*(uint64_t(M-1)*ld+j.K)>xcap||
           4*(uint64_t(j.yoff)+uint64_t(M-1)*j.ldy+j.rows)>b.y-b.yoff)return {};
        p.tile0[i]=p.tiles;p.tiles+=j.rows/8+uint32_t(j.rows%8!=0);
        // Reject all output overlaps across token/job rows, even stale
        // aliases hidden by a different yoff/ldy. No added scratch.
        for(unsigned t=0;t<M;t++)for(unsigned k=0;k<=i;k++){
            auto q=jobs[k];
            for(unsigned u=0;u<M;u++){
                if(i==k&&t==u)continue;
                uint64_t a=uint64_t(j.yoff)+uint64_t(t)*j.ldy,c=uint64_t(q.yoff)+uint64_t(u)*q.ldy;
                if(a<c+q.rows&&c<a+j.rows)return {};
            }
        }
    }
    return p;
}
} // namespace r81f1
