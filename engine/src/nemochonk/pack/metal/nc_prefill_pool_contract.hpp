// Research CPU state contract. No scheduler/threads/Director IPC/GPU.
#pragma once
#include "nc_slot_lifecycle.hpp"
#include <array>
#include <algorithm>

#include <optional>
namespace p1 {
enum class VideoPhase {Unknown,None,Pending,Active};
struct Policy {
    uint64_t epoch=0; VideoPhase video=VideoPhase::Unknown;
    unsigned preferred=4; // Director/operator chooses 1 or 2 only under video lease
    bool trusted=false,admission_ok=false; // actual existing local IPC and resource gate
    uint64_t authority=0, observed_ns=0, expires_ns=0;
};
struct Authority {
    uint64_t epoch,authority,now_ns;
    bool trusted;
};
constexpr uint64_t kMaxFreshNs=30000000000ull; // candidate 30s lease snapshot bound, fail closed
inline bool fresh(Policy p,uint64_t now){
    return p.trusted&&p.epoch&&p.authority&&p.observed_ns&&p.observed_ns<=now&&
       now<p.expires_ns&&p.expires_ns-p.observed_ns<=kMaxFreshNs;
}
inline bool valid_count(unsigned n){return n==1||n==2||n==4;}
inline unsigned target(Policy p,unsigned current,uint64_t prior_epoch){
    if(!p.trusted||!p.epoch||p.epoch<prior_epoch||!valid_count(current))return current;
    if(p.video==VideoPhase::Pending||p.video==VideoPhase::Active){
        if(p.preferred!=1&&p.preferred!=2)return current;
        return std::min(p.preferred,current); // never grow while video holds budget
    }
    if(p.video==VideoPhase::None&&p.admission_ok)return 4;
    return current;
}
struct Ticket {
    unsigned slot; uint64_t rid,generation,chunk;
    bool operator==(const Ticket&)const=default;
};
enum class State {Absent,Free,Leased,Draining,Retiring,Growing,Poison};
struct Cell {
    State state=State::Absent;
    uint64_t identity=0,sequence=0,last_event=0;
    std::optional<Ticket> lease;
};
enum class Fence {Complete,ErrorFenced,Unknown};
struct NativeAllocationProof {
    uint64_t identity,event,bytes;
    bool all_refs_clear=false,allocation_observed=false;
};
// Call under existing run_multi_rid mutex. Does not own a mutex, queue or policy authority.
// Caller retains workspace identity during a command buffer, and must not reset/reuse
// a poisoned cell. Existing worker cv FIFO remains the sole scheduling loop.
class Pool {
    std::array<Cell,4> c_{};
    uint64_t epoch_=0;
    Policy accepted_{};
    unsigned goal_=0;
    bool poisoned_=false; // unknown fence stops all resize and lease work
public:
    explicit Pool(std::array<uint64_t,4> identities,unsigned initial=4) {
        goal_=initial;
        if(!valid_count(initial)){poisoned_=true;return;}
        for(unsigned i=0;i<4;i++){
            if(i>=initial){if(identities[i])poisoned_=true;continue;}
            if(!identities[i]){poisoned_=true;continue;}
            for(unsigned j=0;j<i;j++)if(identities[i]==identities[j])poisoned_=true;
            c_[i].identity=identities[i];c_[i].state=State::Free;
        }
    }
    unsigned goal()const{return goal_;}
    const Cell& at(unsigned i)const{return c_.at(i);}
    bool poisoned()const{return poisoned_;}
    unsigned allocated()const{
        unsigned n=0;for(auto& c:c_)if(c.state!=State::Absent&&c.state!=State::Growing)++n;return n;
    }
    // Epoch comes from the authenticated already existing Director snapshot; a
    // repeated epoch cannot change the decision. No caller-created H3 authority.
    bool policy(Policy p,uint64_t now){
        // A malformed/stale/unknown authoritative observation revokes resize
        // permission without changing existing resource accounting.
        if(poisoned_||!fresh(p,now)||p.epoch<=epoch_||p.video==VideoPhase::Unknown||
           ((p.video==VideoPhase::Pending||p.video==VideoPhase::Active)&&p.preferred!=1&&p.preferred!=2)){
            accepted_={};return false;
        }
        unsigned next=target(p,goal_,epoch_);
        if(p.video==VideoPhase::Unknown||!valid_count(next))return false;
        epoch_=p.epoch;accepted_=p;goal_=next;
        for(unsigned i=0;i<4;i++) {
            auto& x=c_[i];
            if(i>=goal_&&x.state==State::Free)x.state=State::Draining;
            else if(i<goal_&&x.state==State::Draining)x.state=State::Free;
        }
        return true;
    }
    // Caller verifies exact active RID/generation with dispatcher and oldest
    // eligible FIFO waiter before invoking. No reacquisition during a chunk.
    std::optional<unsigned> acquire(Ticket t,bool active,bool oldest){
        if(poisoned_||!active||!oldest||t.slot>=4||!t.rid||!t.generation||!t.chunk)return {};
        for(auto& x:c_)if(x.lease&&x.lease->slot==t.slot)return {};
        for(unsigned i=0;i<goal_;i++){
            auto& x=c_[i];if(x.state!=State::Free)continue;
            x.state=State::Leased;x.lease=t;return i;
        }
        return {};
    }
    // Event unique monotonic for this retained resource; caller verifies exact
    // GPU CB(s) fence including main forward, DMTP tail+copy, and native refs.
    bool release(unsigned i,Ticket t,Fence f,uint64_t event,bool refs_clear){
        if(i>=4)return false;auto& x=c_[i];
        if(x.state!=State::Leased||!x.lease||*x.lease!=t)return false;
        if(f==Fence::Unknown||!event||event<=x.last_event||!refs_clear){x.state=State::Poison;poisoned_=true;return false;}
        // Known error is not a successful chunk. Require whole slot invalidate
        // first under existing engine failure path; do not reuse this bundle.
        if(f==Fence::ErrorFenced){x.state=State::Poison;poisoned_=true;return false;}
        x.last_event=event;x.lease.reset();x.state=i<goal_?State::Free:State::Draining;
        return true;
    }
    bool authorized(Authority a, bool grow)const{
        if(poisoned_||!a.trusted||a.epoch!=epoch_||a.authority!=accepted_.authority||
           !fresh(accepted_,a.now_ns))return false;
        return grow ? (accepted_.video==VideoPhase::None&&accepted_.admission_ok) :
          (accepted_.video==VideoPhase::Pending||accepted_.video==VideoPhase::Active);
    }
    std::optional<uint64_t> begin_retire(unsigned i,Authority a){
        if(!authorized(a,false)||i>=4||i<goal_)return {};
        auto& x=c_[i];if(x.state!=State::Draining||x.lease||x.sequence==UINT64_MAX)return {};
        x.state=State::Retiring;return ++x.sequence;
    }
    bool finish_retire(unsigned i,uint64_t seq,NativeAllocationProof p,Authority a){
        if(i>=4)return false;auto& x=c_[i];
        if(x.state!=State::Retiring||seq!=x.sequence)return false;
        if(!authorized(a,false)||p.identity!=x.identity||!p.event||p.event<=x.last_event||!p.bytes||
           !p.all_refs_clear||!p.allocation_observed){x.state=State::Poison;poisoned_=true;return false;}
        x.last_event=p.event;x.identity=0;x.state=State::Absent;return true;
    }
    std::optional<uint64_t> begin_grow(unsigned i,bool admitted,Authority a){
        if(!authorized(a,true)||!admitted||i>=goal_)return {};
        auto& x=c_[i];if(x.state!=State::Absent||x.sequence==UINT64_MAX)return {};
        x.state=State::Growing;return ++x.sequence;
    }
    bool finish_grow(unsigned i,uint64_t seq,NativeAllocationProof p,bool admitted,Authority a){
        if(i>=4)return false;auto& x=c_[i];
        if(x.state!=State::Growing||seq!=x.sequence)return false;
        bool unique=true;for(unsigned j=0;j<4;j++)if(j!=i&&c_[j].identity==p.identity)unique=false;
        if(!authorized(a,true)||!admitted||i>=goal_||!p.identity||!unique||!p.event||p.event<=x.last_event||!p.bytes||!p.allocation_observed){
            // Caller owns candidate rollback/free receipt, no new alloc exposed.
            x.state=State::Poison;poisoned_=true;return false;
        }
        x.identity=p.identity;x.last_event=p.event;x.state=State::Free;return true;
    }
};
} // namespace p1
