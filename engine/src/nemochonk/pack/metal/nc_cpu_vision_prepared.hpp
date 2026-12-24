// Host-only prepared CPU vision payload for an independent staging controller.
// Caller serializes encoder work, passes synchronous CPU callbacks, and owns RID.
#pragma once
#include "nc_vision_retained.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace ncslot {
struct CpuVisionPlan {uint32_t embeddings=0,positions=0, width=0,height=0;};
struct CpuVisionSpan {uint32_t start=0,count=0;std::vector<uint16_t> rows;};
struct PreparedCpuVision {
    // Lease destroyed last: vectors release before budget is returned.
    VisionRowsLease lease;
    uint64_t rid;
    uint64_t event_seq=0;
    double started=0;
    std::vector<int> ids;
    std::vector<CpuVisionSpan> spans;
    explicit PreparedCpuVision(VisionRetained& pool,uint64_t id):lease(&pool),rid(id){}
    void release_rows_after_prefill(){spans.clear();lease.release();}
};
using CpuVisionProbe=std::function<bool(const std::string&,uint64_t,CpuVisionPlan&,std::string&)>;
using CpuVisionEncode=std::function<bool(const std::string&,uint64_t,std::vector<uint16_t>&,CpuVisionPlan&,std::string&)>;
inline std::unique_ptr<PreparedCpuVision> prepare_cpu_vision(
    uint64_t rid,const std::vector<int>& ids,const std::vector<std::string>& images,uint32_t ctx,
    VisionRetained& retained,uint64_t budget,const CpuVisionProbe& probe,const CpuVisionEncode& encode,
    const std::function<bool()>& stopped,std::string& err) {
    if(!rid||!budget||!ctx||images.empty()||ids.empty()||ids.size()>=ctx||images.size()!=size_t(std::count(ids.begin(),ids.end(),10))){
        err="invalid CPU vision request geometry";return {};
    }
    for(int id:ids)if(id<0||id>=262144){err="invalid CPU vision token";return {};}
    const uint64_t avail=retained.remaining(budget);
    uint64_t expected=ids.size()-images.size(),held=0;
    std::vector<CpuVisionPlan> plans;
    for(const auto& path:images){
        if(stopped()||held>=avail){err="CPU vision cancelled or budget exhausted";return {};}
        CpuVisionPlan p{};
        if(!probe(path,avail-held,p,err))return {};
        // Existing validated geometry: learned break embeddings and final text ID13 excluded from rows.
        if(!p.embeddings||!p.width||!p.height||p.embeddings>=ctx||p.positions!=uint64_t(p.embeddings)+1||
           p.positions>=ctx||expected+p.positions+1>=ctx){err="CPU vision expanded context";return {};}
        const uint64_t bytes=uint64_t(p.embeddings)*3072*2;
        if(bytes>avail-held){err="CPU vision retained plan exceeds shared budget";return {};}
        held+=bytes;expected+=p.positions;plans.push_back(p);
    }
    auto result=std::make_unique<PreparedCpuVision>(retained,rid);
    result->ids.reserve(size_t(expected));
    held=0;size_t ip=0;
    for(int id:ids){
        if(id!=10){result->ids.push_back(id);continue;}
        if(stopped()||held>=avail){err="CPU vision cancelled or budget exhausted";return {};}
        CpuVisionSpan span;
        CpuVisionPlan p{},want=plans[ip];
        // Synchronous encode callback must join all workers even on failure.
        if(!encode(images[ip++],avail-held,span.rows,p,err))return {};
        if(stopped()){err="CPU vision cancelled after encoder completed";return {};}
        if(p.embeddings!=want.embeddings||p.positions!=want.positions||p.width!=want.width||p.height!=want.height||
           span.rows.size()!=size_t(p.embeddings)*3072){err="CPU vision geometry changed after preflight";return {};}
        held+=span.rows.size()*sizeof(uint16_t);
        span.start=uint32_t(result->ids.size());span.count=p.embeddings;
        result->ids.insert(result->ids.end(),p.embeddings,10);
        result->ids.push_back(13);
        result->spans.push_back(std::move(span));
    }
    if(stopped()||result->ids.size()!=expected){err="CPU vision cancelled or inconsistent expanded prompt";return {};}
    // All GPU-independent CPU work returned before byte ownership becomes visible.
    if(!result->lease.hold(held,budget)){err="aggregate CPU vision retained rows exceed shared budget";return {};}
    return result;
}
} // namespace ncslot
