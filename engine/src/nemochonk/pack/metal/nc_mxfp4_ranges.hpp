#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace nc_mxmem {
struct Range { uint64_t begin=0, end=0; };
inline bool page_up(uint64_t n, uint64_t page, uint64_t& out) {
    if(!page || n>std::numeric_limits<uint64_t>::max()-(page-1))return false;
    out=(n+page-1)/page*page;return true;
}
// Only coalesce adjacent or overlapping pages in exact mode. A complete
// intervening page may contain trunk data and must not become a GPU resource.
inline bool join(uint64_t begin,uint64_t end,uint64_t next_begin,uint64_t next_end,
                 uint64_t cap,bool exact) {
    if(end<=begin||next_end<=next_begin||next_begin<begin||!cap)return false;
    if(exact && next_begin>end)return false;
    return std::max(end,next_end)-begin<=cap;
}
// Complement the merged expert pages within strictly full data pages. Reject
// invalid spans rather than clipping away a possible live expert allocation.
inline bool uncovered(uint64_t data_start,uint64_t file_len,uint64_t page,
                      std::vector<Range> chunks,std::vector<Range>& out) {
    out.clear();
    uint64_t lo=0,mapped_end=0;
    if(!page||data_start>file_len||!page_up(data_start,page,lo)||
       !page_up(file_len,page,mapped_end))return false;
    const uint64_t hi=file_len/page*page;
    for(auto r:chunks)if(r.begin%page||r.end%page||r.begin>=r.end||r.end>mapped_end)return false;
    if(lo>=hi)return true;
    std::sort(chunks.begin(),chunks.end(),[](auto a,auto b){return a.begin<b.begin;});
    uint64_t cur=lo;
    for(auto r:chunks){
        if(r.end<=lo||r.begin>=hi)continue;
        uint64_t b=std::max(lo,r.begin), e=std::min(hi,r.end);
        if(b>cur)out.push_back({cur,b});
        cur=std::max(cur,e);
        if(cur>=hi)break;
    }
    if(cur<hi)out.push_back({cur,hi});
    return true;
}
}
