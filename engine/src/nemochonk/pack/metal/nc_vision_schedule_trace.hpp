// Bounded, opt-in host-only schedule ledger. The callers alone own Metal
// submit/fence; this header cannot issue a GPU command or wait.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <cstddef>
namespace strata::nemochonk {
struct ScheduleHist {
    // Bucket upper bounds 1,2,4,...,2^22 us; final bucket is overflow.
    static constexpr size_t bins=24;
    std::array<uint64_t,bins> histogram{};
    uint64_t n=0;
    double sum_us=0,max_us=0;
    void add(double us){
        if(!std::isfinite(us)||us<0)return;
        size_t i=0;double bound=1;
        while(i+1<bins&&us>bound){++i;bound*=2;}
        ++histogram[i];++n;sum_us+=us;max_us=std::max(max_us,us);
    }
    double upper(double q)const{
        if(!n||q<=0||q>1)return -1;
        const auto target=uint64_t(std::ceil(q*double(n)));
        uint64_t tally=0;
        for(size_t i=0;i<bins;++i){tally+=histogram[i];if(tally>=target)return i+1==bins?max_us:double(uint64_t{1}<<i);}
        return -1;
    }
};
enum class VisionCBStage:uint8_t { Linear, AttentionQK, AttentionPV, AttentionFused, Count };
constexpr const char* stage_name(VisionCBStage s){
    switch(s){case VisionCBStage::Linear:return "linear";case VisionCBStage::AttentionQK:return "attention_qk";
    case VisionCBStage::AttentionPV:return "attention_pv";case VisionCBStage::AttentionFused:return "attention_fused";default:return "invalid";}
}
struct VisionCBSample {
    uint64_t seq=0;
    VisionCBStage stage=VisionCBStage::Linear;
    double encode_begin=0,commit_begin=0,commit_return=0,wait_return=0,gpu_start=0,gpu_end=0; // all seconds
    unsigned status=0;
};
struct VisionStageStats {
    uint64_t count=0,failed=0,bad_cpu=0,bad_gpu=0,bad_axis=0;
    ScheduleHist encode,commit,post_commit_wait,gpu,queue_lower,observed_lag,wake_after_commit,gpu_remaining,commit_gpu_overlap;
    void add(const VisionCBSample& r){
        ++count;
        if(r.status!=4){++failed;return;} // MTLCommandBufferStatusCompleted
        const auto finite=[](double x){return std::isfinite(x)&&x>0;};
        const bool cpu=finite(r.encode_begin)&&finite(r.commit_begin)&&finite(r.commit_return)&&finite(r.wait_return)&&
                       r.encode_begin<=r.commit_begin&&r.commit_begin<=r.commit_return&&r.commit_return<=r.wait_return;
        const bool gpu_ok=finite(r.gpu_start)&&finite(r.gpu_end)&&r.gpu_start<r.gpu_end;
        constexpr double us=1e6;
        if(cpu){encode.add((r.commit_begin-r.encode_begin)*us);commit.add((r.commit_return-r.commit_begin)*us);post_commit_wait.add((r.wait_return-r.commit_return)*us);}else ++bad_cpu;
        if(gpu_ok)gpu.add((r.gpu_end-r.gpu_start)*us);else ++bad_gpu;
        if(!cpu||!gpu_ok||r.gpu_start<r.commit_begin||r.gpu_end>r.wait_return){++bad_axis;return;}
        queue_lower.add(std::max(0.0,r.gpu_start-r.commit_return)*us);
        observed_lag.add((r.wait_return-r.gpu_end)*us);
        wake_after_commit.add((r.wait_return-std::max(r.gpu_end,r.commit_return))*us);
        gpu_remaining.add(std::max(0.0,r.gpu_end-std::max(r.gpu_start,r.commit_return))*us);
        commit_gpu_overlap.add(std::max(0.0,std::min(r.gpu_end,r.commit_return)-r.gpu_start)*us);
    }
};
inline void print_schedule_hist(FILE* f,const char* kind,int pid,uint64_t rid,unsigned slot,const char* stage,const char* metric,const ScheduleHist& h) {
    if(!h.n)return;
    std::fprintf(f,"%s pid=%d rid=%llu slot=%u stage=%s metric=%s n=%llu sum_us=%.3f max_us=%.3f p50_upper_us=%.3f p95_upper_us=%.3f p99_upper_us=%.3f\n",
        kind,pid,(unsigned long long)rid,slot,stage,metric,(unsigned long long)h.n,h.sum_us,h.max_us,h.upper(.50),h.upper(.95),h.upper(.99));
}
class VisionScheduleTrace {
    // Uniform reservoir over the whole request; no model RNG consumed.
    uint64_t rng_=0x1f123bb5ab90843full;
public:
    static constexpr size_t sample_limit=128;
    uint64_t count=0;
    std::array<VisionStageStats,size_t(VisionCBStage::Count)> stats{};
    std::array<VisionCBSample,sample_limit> samples{};
    size_t kept=0;
    void add(VisionCBSample s){
        const auto i=size_t(s.stage);if(i>=stats.size())return;
        s.seq=++count;stats[i].add(s);
        if(kept<sample_limit){samples[kept++]=s;return;}
        rng_^=rng_>>12;rng_^=rng_<<25;rng_^=rng_>>27;
        const auto n=(rng_*0x2545F4914F6CDD1Dull)%count;
        if(n<sample_limit)samples[size_t(n)]=s;
    }
    void report(FILE* f,int pid,uint64_t rid,unsigned slot,const char* outcome)const{
        for(size_t i=0;i<stats.size();++i){
            const auto& s=stats[i];if(!s.count)continue;const auto* p=stage_name(VisionCBStage(i));
            std::fprintf(f,"VISION_SCHEDULE stage=%s pid=%d rid=%llu slot=%u count=%llu failed=%llu bad_cpu=%llu bad_gpu=%llu bad_axis=%llu\n",p,pid,(unsigned long long)rid,slot,(unsigned long long)s.count,(unsigned long long)s.failed,(unsigned long long)s.bad_cpu,(unsigned long long)s.bad_gpu,(unsigned long long)s.bad_axis);
#define NC_VSH(M) print_schedule_hist(f,"VISION_SCHEDULE_HIST",pid,rid,slot,p,#M,s.M)
            NC_VSH(encode);NC_VSH(commit);NC_VSH(post_commit_wait);NC_VSH(gpu);NC_VSH(queue_lower);NC_VSH(observed_lag);NC_VSH(wake_after_commit);NC_VSH(gpu_remaining);NC_VSH(commit_gpu_overlap);
#undef NC_VSH
        }
        for(size_t j=0;j<kept;++j){
            const auto& r=samples[j];
            std::fprintf(f,"VISION_SCHEDULE_CB pid=%d rid=%llu slot=%u seq=%llu stage=%s encode_begin=%.9f commit_begin=%.9f commit_return=%.9f wait_return=%.9f gpu_start=%.9f gpu_end=%.9f status=%u\n",
                pid,(unsigned long long)rid,slot,(unsigned long long)r.seq,stage_name(r.stage),r.encode_begin,r.commit_begin,r.commit_return,r.wait_return,r.gpu_start,r.gpu_end,r.status);
        }
        std::fprintf(f,"VISION_SCHEDULE_END pid=%d rid=%llu slot=%u total=%llu samples=%zu outcome=%s\n",pid,(unsigned long long)rid,slot,(unsigned long long)count,kept,outcome);
    }
};
struct TextScheduleTrace {
    uint64_t rid=0,count=0,bad=0,out_of_order=0,overlap=0;
    double first_gpu=0,last_begin=0,last_end=0,union_us=0;
    ScheduleHist span,gap,observed;
    void reset(uint64_t r){*this=TextScheduleTrace{};rid=r;}
    void add(double b,double e,double o,unsigned status){
        ++count;
        if(status!=4||!std::isfinite(b)||!std::isfinite(e)||!std::isfinite(o)||b<=0||e<=b||o<e){++bad;return;}
        span.add((e-b)*1e6);observed.add((o-e)*1e6);
        if(!first_gpu){first_gpu=b;last_begin=b;last_end=e;union_us=(e-b)*1e6;return;}
        if(b<last_begin){++out_of_order;return;}
        if(b<last_end)++overlap;else gap.add((b-last_end)*1e6);
        union_us+=std::max(0.0,e-std::max(b,last_end))*1e6;
        last_begin=b;last_end=std::max(e,last_end);
    }
    void report(FILE* f,int pid,unsigned slot,int made,double decode_ms,int acc,int draft,const char* finish,unsigned old_trace_count,unsigned old_trace_limit,uint64_t omitted)const{
        if(!rid)return;
        std::fprintf(f,"TEXT_SCHEDULE_END pid=%d rid=%llu slot=%u cb_count=%llu bad=%llu out_of_order=%llu same_rid_overlap=%llu first_gpu=%.9f last_gpu=%.9f union_us=%.3f emitted_tokens=%d decode_ms=%.3f mtp_accepted=%d mtp_drafted=%d finish=%s rid_gpu_count=%u rid_gpu_limit=%u rid_gpu_omitted=%llu\n",
            pid,(unsigned long long)rid,slot,(unsigned long long)count,(unsigned long long)bad,(unsigned long long)out_of_order,(unsigned long long)overlap,first_gpu,last_end,union_us,made,decode_ms,acc,draft,finish,old_trace_count,old_trace_limit,(unsigned long long)omitted);
        print_schedule_hist(f,"TEXT_SCHEDULE_HIST",pid,rid,slot,"decode","span",span);
        print_schedule_hist(f,"TEXT_SCHEDULE_HIST",pid,rid,slot,"decode","gap",gap);
        print_schedule_hist(f,"TEXT_SCHEDULE_HIST",pid,rid,slot,"decode","observed_lag",observed);
    }
};
}
