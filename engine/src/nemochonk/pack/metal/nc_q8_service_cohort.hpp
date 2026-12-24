#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace ncslot {
struct CohortLease { unsigned slot; uint64_t rid, generation; };
struct CohortRow { CohortLease lease; uint32_t position, token; uint32_t rows=1; };
enum class CohortStatus { Projected, Cancelled, Rejected, ErrorFenced, Poisoned };
enum class CohortFence { Complete, Error, Unknown };
// Index groups for immutable head projection. Preserve original grouping
// when ceil(total_rows/4) cannot reduce dispatches; never pad or duplicate.
struct CohortHeadRow { size_t request; uint32_t local_row; };
inline std::vector<std::vector<CohortHeadRow>> pack_cohort_heads(const std::vector<CohortRow>& rows){
    size_t total=0;for(auto&r:rows){if(!r.rows||r.rows>4)return{};total+=r.rows;}
    if(rows.empty()||rows.size()>4)return{};
    std::vector<std::vector<CohortHeadRow>> out;
    const bool reuse=(total+3)/4<rows.size();
    for(size_t i=0;i<rows.size();++i){
        if(!reuse)out.emplace_back();
        for(uint32_t j=0;j<rows[i].rows;j++){
            if(reuse&&(out.empty()||out.back().size()==4))out.emplace_back();
            out.back().push_back({i,j});
        }
    }
    return out;
}


// CPU rendezvous / lifetime coordinator only. Batch callback owns native
// gather/projection/scatter and must return after all native fences are known.
// A worker submits one already-fenced T1 prefix and blocks until result;
// it arithmetically consumes no further token before successful commit.
class Q8Cohort {
    struct Slot {
        uint64_t rid=0,generation=0;
        bool cancelled=false,poisoned=false,eligible=false;
        std::optional<CohortRow> issued;
        bool projected=false,waiting=false,preclaimed=false;
        std::optional<uint32_t> next;
    };
    struct Work {
        CohortRow row;
        bool done=false;
        CohortStatus result=CohortStatus::Rejected;
    };
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::array<Slot,4> slots_{};
    std::deque<std::shared_ptr<Work>> queue_;
    bool closing_=false,fatal_=false;
    const unsigned count_;
    const std::chrono::microseconds wait_;
    std::function<CohortFence(const std::vector<CohortRow>&)> batch_;
    std::thread worker_;
    static bool same(const CohortLease&a,const CohortLease&b){return a.slot==b.slot&&a.rid==b.rid&&a.generation==b.generation;}
    static bool same(const CohortRow&a,const CohortRow&b){return same(a.lease,b.lease)&&a.position==b.position&&a.token==b.token&&a.rows==b.rows;}
    bool live_locked(const CohortLease& l)const {
        if(l.slot>=count_||!l.rid||!l.generation||fatal_)return false;
        const auto&s=slots_[l.slot];return s.rid==l.rid&&s.generation==l.generation&&!s.cancelled&&!s.poisoned;
    }
    void done_locked(const std::shared_ptr<Work>&w,CohortStatus r){w->result=r;w->done=true;}
    void loop(){
        std::unique_lock<std::mutex> lock(m_);
        for(;;){
            cv_.wait(lock,[&]{return closing_||!queue_.empty();});
            if(closing_&&queue_.empty())return;
            const auto deadline=std::chrono::steady_clock::now()+wait_;
            cv_.wait_until(lock,deadline,[&]{return closing_||queue_.size()>=count_;});
            std::vector<std::shared_ptr<Work>> picked;
            std::vector<CohortRow> rows;
            while(!queue_.empty()&&picked.size()<count_){
                auto w=queue_.front();queue_.pop_front();
                if(!live_locked(w->row.lease)||closing_){done_locked(w,fatal_?CohortStatus::Poisoned:CohortStatus::Cancelled);continue;}
                picked.push_back(w);rows.push_back(w->row);
            }
            cv_.notify_all();
            if(rows.empty())continue;
            lock.unlock();
            CohortFence fence=CohortFence::Unknown;
            try {fence=batch_(rows);}catch(...){fence=CohortFence::Unknown;}
            lock.lock();
            if(fence==CohortFence::Unknown)fatal_=true;
            for(auto&w:picked){
                auto&s=slots_[w->row.lease.slot];
                if(fence==CohortFence::Unknown){s.poisoned=true;done_locked(w,CohortStatus::Poisoned);}
                else if(fence==CohortFence::Error){done_locked(w,CohortStatus::ErrorFenced);}
                else if(closing_||!live_locked(w->row.lease)){done_locked(w,CohortStatus::Cancelled);}
                else{s.projected=true;done_locked(w,CohortStatus::Projected);}
            }
            cv_.notify_all();
        }
    }
public:
    Q8Cohort(unsigned count,std::chrono::microseconds wait,std::function<CohortFence(const std::vector<CohortRow>&)> batch)
      :count_(std::min(4u,count)),wait_(wait),batch_(std::move(batch)),worker_([this]{loop();}){}
    ~Q8Cohort(){shutdown();}
    Q8Cohort(const Q8Cohort&)=delete;Q8Cohort&operator=(const Q8Cohort&)=delete;
    void shutdown(){{std::lock_guard<std::mutex> l(m_);closing_=true;cv_.notify_all();}if(worker_.joinable())worker_.join();}
    std::optional<CohortLease> begin(unsigned slot,uint64_t rid){
        std::lock_guard<std::mutex> l(m_);if(slot>=count_||!rid||fatal_||closing_)return{};
        for(auto& other:slots_)if(other.rid==rid)return{};
        auto&s=slots_[slot];if(s.rid||s.poisoned||s.generation==UINT64_MAX)return{};
        ++s.generation;s.rid=rid;s.cancelled=false;s.eligible=false;s.issued.reset();s.projected=false;s.waiting=false;s.preclaimed=false;s.next.reset();return CohortLease{slot,rid,s.generation};
    }
    std::optional<CohortLease> current(unsigned slot,uint64_t rid)const{
        std::lock_guard<std::mutex> l(m_);if(slot>=count_||slots_[slot].rid!=rid||!rid)return{};
        return CohortLease{slot,rid,slots_[slot].generation};
    }
    bool active(const CohortLease& x)const{std::lock_guard<std::mutex>l(m_);return live_locked(x)&&!closing_;}
    bool eligible(const CohortLease& l,bool value){
        std::lock_guard<std::mutex> lock(m_);if(!live_locked(l)||closing_)return false;
        slots_[l.slot].eligible=value;return true;
    }
    bool multiple_eligible()const{
        std::lock_guard<std::mutex> lock(m_);unsigned n=0;for(unsigned i=0;i<count_;i++){const auto&s=slots_[i];if(s.rid&&s.eligible&&!s.cancelled&&!s.poisoned)++n;}return !fatal_&&!closing_&&n>=2;
    }
    void cancel(unsigned slot,uint64_t rid){
        std::lock_guard<std::mutex> l(m_);if(slot<count_&&rid&&slots_[slot].rid==rid)slots_[slot].cancelled=true;cv_.notify_all();
    }
    CohortStatus submit(CohortRow row){
        std::unique_lock<std::mutex> l(m_);
        if(!live_locked(row.lease)||closing_)return fatal_?CohortStatus::Poisoned:CohortStatus::Cancelled;
        auto&s=slots_[row.lease.slot];
        if(s.issued||row.token>=262144||!row.rows||row.rows>4||(s.next&&*s.next!=row.position)||row.position==UINT32_MAX)return CohortStatus::Rejected;
        s.issued=row;s.projected=false;s.waiting=true;s.preclaimed=false;
        auto w=std::make_shared<Work>();w->row=row;queue_.push_back(w);cv_.notify_all();
        cv_.wait(l,[&]{return w->done;});s.waiting=false;return w->result;
    }
    // Verify preclaim under dispatcher mutex before any accepted token is
    // published. Local fused verify creates a logical descriptor only; the
    // caller must already have fenced original private verify+argmax.
    bool preclaim_verify(const CohortRow& row,bool local) {
        std::lock_guard<std::mutex> lock(m_);
        if(!live_locked(row.lease)||closing_||(!local&&row.rows<2)||!row.rows||row.rows>4||row.token>=262144)return false;
        auto&s=slots_[row.lease.slot];if(s.waiting||s.preclaimed||(s.next&&*s.next!=row.position))return false;
        if(local){if(s.issued)return false;s.issued=row;s.projected=true;}
        else if(!s.issued||!same(*s.issued,row)||!s.projected)return false;
        s.preclaimed=true;return true;
    }
    // Caller serializes with RID STOP/token publication under dispatcher m.
    // A successful claim means exactly one token may be emitted for this row.
    bool commit(const CohortRow&row,uint32_t consumed=1){
        std::lock_guard<std::mutex>l(m_);
        if(!live_locked(row.lease)||closing_||!consumed||consumed>row.rows||row.position>UINT32_MAX-consumed)return false;
        auto&s=slots_[row.lease.slot];if(!s.issued||!same(*s.issued,row)||!s.projected||s.waiting||(row.rows>1&&!s.preclaimed))return false;
        s.issued.reset();s.projected=false;s.preclaimed=false;s.next=row.position+consumed;return true;
    }
    // Native local verify groups of four already use NT4; record accepted
    // advance without fake cohort scheduling. No outstanding descriptor allowed.
    bool advance_local(const CohortLease& l,uint32_t position,uint32_t consumed) {
        std::lock_guard<std::mutex> lock(m_);
        if(!live_locked(l)||closing_||!consumed||consumed>4||position>UINT32_MAX-consumed)return false;
        auto&s=slots_[l.slot];if(s.issued||s.waiting||(s.next&&*s.next!=position))return false;
        s.next=position+consumed;return true;
    }
    // Only after worker has fenced all of its prefix/argmax work and reset
    // invalidated state on cancellation/error. Unknown fences are never reusable.
    bool finish(unsigned slot,uint64_t rid){
        std::lock_guard<std::mutex>l(m_);
        if(slot>=count_||!rid||slots_[slot].rid!=rid||slots_[slot].poisoned||fatal_)return false;
        auto&s=slots_[slot];if(s.waiting||(s.projected&&!s.cancelled))return false;s.rid=0;s.cancelled=false;s.eligible=false;s.issued.reset();s.projected=false;s.preclaimed=false;s.next.reset();return true;
    }
};
}
