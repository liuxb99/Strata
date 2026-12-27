#pragma once
// CPU-only isolated policy contract. No Metal dispatch, sampler or model load.
// Measured input receipts are caller-owned, not a GPU or parity attestation.
#include <array>
#include <cstdint>
#include <limits>
#include <algorithm>
namespace strata::glimmer {
inline bool parse_adaptive_dflash_flag(const char* v,bool& enabled) noexcept {
    enabled=false;
    if (!v || (v[0]=='0' && v[1]=='\0')) return true;
    if (v[0]=='1' && v[1]=='\0') {enabled=true;return true;}
    return false;
}
enum class AdaptiveAction : uint8_t { Stock, KeepTaps, Draft, PlainNoTaps, Done, Hold };
struct AdaptiveTapProof {
    uint64_t epoch=0, fence=0;
    int64_t begin=0,end=0; // contiguous committed taps only, half-open
};
struct AdaptiveStart {
    bool enabled=false, greedy=false, suffix=false, penalties=false, solo=false;
    // matched OFF measurement identity is caller-pinned, not authenticated here.
    uint64_t epoch=0, profile_id=0, reference_profile_id=0, off_ns_per_token=0;
    int64_t position=0, context=0;
    AdaptiveTapProof taps{};
};
struct AdaptivePlan {
    AdaptiveAction action=AdaptiveAction::Hold;
    uint64_t epoch=0,ticket=0;
    int64_t position=0;
    int k=0; // verify rows = k+1; physical proposal width always 16
    bool measured=false;
};
struct AdaptiveReceipt {
    AdaptivePlan plan{};
    uint64_t elapsed_ns=0,fence=0;
    int offered=0,accepted=0,retained=0; // actual retained output; not raw matches
    int committed_rows=0; // actual target/tap commit rows before output callback
    bool terminal=false;
    AdaptiveTapProof taps{};
};
class AdaptiveDFlashContract {
public:
    static constexpr int window=2048, physical_width=16, max_context=1048576;
    static constexpr int samples_per_arm=4;
    static constexpr uint64_t max_elapsed_ns=60000000000ULL;
    static constexpr uint64_t max_off_ns_per_token=10000000000ULL;
    static constexpr std::array<int,5> ks{{0,4,7,8,15}};
    bool begin(const AdaptiveStart& s) noexcept {
        // Not possible to reset a pending round, or reuse an old epoch.
        if (active_ || pending_ || !s.epoch || s.epoch<=epoch_ ||
            s.position<0 || s.context<1 || s.context>max_context || s.position>s.context) return false;
        epoch_=s.epoch; pos_=s.position; context_=s.context; active_=true;
        poisoned_=false; plain_=false; chosen_=-1; arm_=0; stats_={}; monitor_={};
        last_fence_=0; remaining_generation_=-1; off_ref_=s.off_ns_per_token;
        armed_=s.enabled&&s.greedy&&s.solo&&!s.suffix&&!s.penalties;
        if (!armed_) return true; // unchanged stock route, never claim adaptive active
        // If matched measured OFF reference or current real tap continuity is
        // absent, stay stock (no speculative policy effect or fake observation).
        if (!s.profile_id || s.profile_id!=s.reference_profile_id ||
            !off_ref_ || off_ref_>max_off_ns_per_token || pos_<1 || !tap_ok(s.taps,pos_,0)) {
            armed_=false;return true;
        }
        last_fence_=s.taps.fence;return true;
    }
    AdaptivePlan next(int64_t remaining_generation) noexcept {
        if (!active_||poisoned_||pending_||remaining_generation<0) return {};
        if(armed_ && remaining_generation_>=0 && remaining_generation!=remaining_generation_) {poisoned_=true;return {};}
        if (!remaining_generation || pos_==context_) {active_=false;return {AdaptiveAction::Done,epoch_,0,pos_,0,false};}
        if (!armed_) return {AdaptiveAction::Stock,epoch_,0,pos_,0,false};
        if (ticket_==std::numeric_limits<uint64_t>::max()) {poisoned_=true;return {};}
        remaining_generation_=remaining_generation;
        const int arm=chosen_>=0?chosen_:arm_;
        int k=ks[static_cast<size_t>(arm)];
        AdaptiveAction a=plain_?AdaptiveAction::PlainNoTaps:AdaptiveAction::KeepTaps;
        bool measured=!plain_;
        // Never ask the existing full physical-16 drafter to write beyond
        // context, or count forced short tail width1 toward a K arm.
        if (!plain_&&k>0) {
            if (context_-pos_>=physical_width && remaining_generation>=k+1) a=AdaptiveAction::Draft;
            else {k=0;measured=false;}
        }
        if(a!=AdaptiveAction::Draft)k=0;
        pending_plan_={a,epoch_,++ticket_,pos_,k,measured};pending_=true;return pending_plan_;
    }
    bool observe(const AdaptiveReceipt& r) noexcept {
        if (!match(r.plan) || !r.elapsed_ns || r.elapsed_ns>max_elapsed_ns || r.fence<=last_fence_ ||
            r.retained<1 || r.retained>context_-pos_ || r.retained>remaining_generation_ ||
            r.committed_rows!=r.retained) return fail();
        if (r.plan.action==AdaptiveAction::Draft) {
            if(r.offered!=r.plan.k || r.accepted<0 || r.accepted>r.offered || r.accepted>r.retained ||
               r.retained>r.accepted+1 || (!r.terminal && r.retained!=r.accepted+1)) return fail();
        } else if(r.offered!=0 || r.accepted!=0 || r.retained!=1) return fail();
        const int64_t end=pos_+r.retained;
        if (r.plan.action==AdaptiveAction::PlainNoTaps) {
            if(r.taps.epoch || r.taps.fence || r.taps.begin || r.taps.end) return fail();
        } else if (r.taps.fence!=r.fence || !tap_ok(r.taps,end,last_fence_)) return fail();
        last_fence_=r.fence;pos_=end;pending_=false;
        remaining_generation_-=r.retained;
        // Terminal rows truncated by EOS/STOP/length are real output but not a
        // stationary performance sample. They never bias future K selection.
        if(r.terminal || pos_==context_ || remaining_generation_==0) {active_=false;return true;}
        if(!r.plan.measured || plain_)return true;
        if(chosen_<0) {
            auto& st=stats_[static_cast<size_t>(arm_)];st.add(r.elapsed_ns,r.retained);
            if(st.n==samples_per_arm) {
                ++arm_;
                if(arm_==static_cast<int>(ks.size()))choose();
            }
        } else {
            monitor_.add(r.elapsed_ns,r.retained);
            if(monitor_.n==samples_per_arm) {
                // Hysteresis: chosen arm must remain faster than OFF; if no
                // longer, permanently downgrade this epoch to plain. No hidden
                // re-enable/rebuild after no-taps. Future epochs can start over.
                if(!beats(monitor_,off_ref_,100))plain_=true;
                monitor_={};
            }
        }
        return true;
    }
    bool cancel_after_fence(const AdaptivePlan& p,uint64_t fence) noexcept {
        if(!match(p)||fence<=last_fence_)return fail();
        last_fence_=fence;pending_=false;active_=false;return true;
    }
    bool close_idle() noexcept { if(!active_||pending_)return false;active_=false;return true; }
    bool armed() const noexcept {return active_&&armed_&&!poisoned_;}
    bool plain_latched() const noexcept {return plain_;}
    bool poisoned() const noexcept {return poisoned_;}
    int64_t position() const noexcept {return pos_;}
private:
    struct Measure {uint64_t ns=0,tokens=0;int n=0;void add(uint64_t t,int r) noexcept {ns+=t;tokens+=static_cast<uint64_t>(r);++n;}};
    std::array<Measure,ks.size()> stats_{};Measure monitor_{};
    uint64_t epoch_=0,ticket_=0,last_fence_=0,off_ref_=0;
    int64_t pos_=0,context_=0,remaining_generation_=0;
    bool active_=false,armed_=false,pending_=false,plain_=false,poisoned_=false;
    int arm_=0,chosen_=-1;
    AdaptivePlan pending_plan_{};
    bool tap_ok(const AdaptiveTapProof& t,int64_t end,uint64_t earlier) const noexcept {
        return t.epoch==epoch_&&t.fence>earlier&&t.begin>=0&&t.begin<=std::max<int64_t>(0,end-window)&&t.end==end;
    }
    bool match(const AdaptivePlan& p) const noexcept {
        const auto& q=pending_plan_;
        return active_&&!poisoned_&&pending_&&p.epoch==q.epoch&&p.ticket==q.ticket&&p.position==q.position&&p.action==q.action&&p.k==q.k&&p.measured==q.measured;
    }
    bool fail() noexcept {poisoned_=true;return false;}
    // n=4, elapsed<=60s, retained<=16: all integer products <2^64.
    static bool beats(const Measure& a,uint64_t ref,int pct) noexcept {
        return a.n==samples_per_arm && a.tokens>0 && a.ns*100 < ref*a.tokens*static_cast<uint64_t>(pct);
    }
    void choose() noexcept {
        int best=-1;
        for(int i=1;i<static_cast<int>(ks.size());++i) {
            const auto& s=stats_[static_cast<size_t>(i)];const auto& tap=stats_[0];
            // 5% lower elapsed per actually retained token than both matched OFF
            // and measured keep-tap width1, not max offer or accepted/raw alone.
            if(!beats(s,off_ref_,95)||s.ns*tap.tokens*100>=tap.ns*s.tokens*95)continue;
            if(best<0||s.ns*stats_[static_cast<size_t>(best)].tokens<stats_[static_cast<size_t>(best)].ns*s.tokens)best=i;
        }
        if(best<0){plain_=true;chosen_=0;}else chosen_=best;
    }
};
} // namespace strata::glimmer
