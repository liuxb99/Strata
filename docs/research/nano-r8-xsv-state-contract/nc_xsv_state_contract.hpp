// Research CPU-only guard around Claude's exact d3200705 planner.
// No engine, model, Metal dispatch, numerical kernel or service integration.
#pragma once
#include "upstream/nc_xsv_group.hpp"
#include "nc_slot_row_abi.hpp"
#include <array>
#include <optional>
#include <span>
#include <vector>
namespace xsvstate {
struct Slot {
    uint64_t rid=0,gen=0,owner=0;
    uint32_t next=0,limit=0;
    bool ready=false,fenced=false;
    ncslot::Phase phase=ncslot::Phase::Error;
};
inline std::optional<xsv::Plan> guarded_plan(const std::vector<xsv::Intent>& in,
    const std::array<Slot,4>& slots,uint32_t cursor) {
    xsv::LiveTable live;live.maxctx=0;
    uint64_t owner=0;
    for(unsigned i=0;i<4;i++){
        const auto&s=slots[i];if(!s.rid)continue;
        if(!s.owner||!s.gen||!s.limit||s.next>s.limit||(owner&&owner!=s.owner))return {};
        for(unsigned j=0;j<i;j++)if(slots[j].rid==s.rid)return {};
        owner=s.owner;live.rid[i]=s.rid;live.gen[i]=s.gen;live.maxctx=std::max(live.maxctx,s.limit);
    }
    if(!owner||in.empty()||in.size()>4||cursor>=4)return {};
    std::array<bool,4> seen{};std::vector<xsv::Intent> valid;
    for(auto& it:in){
        unsigned i=it.lease.slot;
        if(i>=4||seen[i])return {};
        seen[i]=true;
        // A stale generation is dropped before inspecting its old request position.
        const auto&s=slots[i];
        if(!it.lease.rid||it.lease.rid!=s.rid||it.lease.gen!=s.gen)continue;
        if(!s.ready||!s.fenced||s.next!=it.pos0||uint64_t(it.pos0)+it.rows>s.limit||
           (it.spec?(it.rows<2||it.rows>4||s.phase!=ncslot::Phase::Verify):(it.rows!=1||s.phase!=ncslot::Phase::PlainDecode)))return {};
        valid.push_back(it);
    }
    if(valid.empty())return xsv::Plan{};
    auto p=xsv::plan_round(valid,live,cursor);
    uint32_t row=0;
    for(auto& seg:p.seg){if(seg.row0!=row||!seg.rows||seg.rows>4||seg.lease.slot>=4)return {};row+=seg.rows;}
    if(row!=p.rows||row>8)return {};
    return p;
}
enum class Tx:uint8_t {Complete,Invalidate,Poison};
// Same queue ordering does not imply predecessor validity. One CPU wait on B
// is safe ONLY if both statuses are terminal and both are Completed.
inline Tx classify_two(ncslot::FenceStatus a,ncslot::FenceStatus b){
    if(a==ncslot::FenceStatus::Unknown||b==ncslot::FenceStatus::Unknown)return Tx::Poison;
    if(a==ncslot::FenceStatus::ErrorFenced||b==ncslot::FenceStatus::ErrorFenced)return Tx::Invalidate;
    return Tx::Complete;
}
struct Completion {xsv::Lease lease;uint32_t pos,rows;bool valid;};
inline Tx classify_verify(const xsv::Plan& p,ncslot::FenceStatus f,std::span<const Completion> receipts){
    if(f==ncslot::FenceStatus::Unknown)return Tx::Poison;
    if(f==ncslot::FenceStatus::ErrorFenced||!p.rows||receipts.size()!=p.seg.size())return Tx::Invalidate;
    std::array<bool,4> seen{};
    for(auto& r:receipts){
        if(!r.valid||r.lease.slot>=4||seen[r.lease.slot])return Tx::Invalidate;
        seen[r.lease.slot]=true;
        auto it=std::find_if(p.seg.begin(),p.seg.end(),[&](auto& x){return x.lease.slot==r.lease.slot;});
        if(it==p.seg.end()||it->lease.rid!=r.lease.rid||it->lease.gen!=r.lease.gen||it->pos0!=r.pos||it->rows!=r.rows)return Tx::Invalidate;
    }
    return Tx::Complete;
}
// A lease snapshot is acquired under the dispatch mutex before submitting.
// It is checked again under that mutex after a *known completed* fence;
// cancel is separate from destruction/reassignment and only suppresses
// publication for the exact retained owner. Caller must hold actual native
// slot reservation through the whole window; this helper does not lock.
struct LeaseGate {
    xsv::Plan plan;
    uint64_t owner=0;
    std::array<uint32_t,4> limit{};
};
inline std::optional<LeaseGate> acquire_gate(const xsv::Plan& p,const std::array<Slot,4>& slots){
    if(!p.rows||p.rows>8||p.seg.empty()||p.seg.size()>4)return {};
    LeaseGate gate{p};
    uint32_t row=0,seen=0;
    for(const auto& seg:p.seg){
        unsigned i=seg.lease.slot;
        if(i>=4||(seen&(1u<<i))||seg.row0!=row||!seg.rows||seg.rows>4)return {};
        for(const auto& old:p.seg)if(old.lease.slot!=i&&old.lease.rid==seg.lease.rid)return {};
        seen|=1u<<i;
        const Slot& s=slots[i];
        if(!s.rid||!s.gen||!s.owner||!s.ready||!s.fenced||s.rid!=seg.lease.rid||s.gen!=seg.lease.gen||
           (gate.owner&&gate.owner!=s.owner)||s.next!=seg.pos0||uint64_t(s.next)+seg.rows>s.limit||
           (seg.rows==1?s.phase!=ncslot::Phase::PlainDecode:s.phase!=ncslot::Phase::Verify))return {};
        gate.owner=s.owner;gate.limit[i]=s.limit;row+=seg.rows;
    }
    if(row!=p.rows)return {};
    return gate;
}
struct PublishGate {Tx tx;uint32_t publish_mask,reset_mask;};
inline PublishGate publish_gate(const LeaseGate& gate,const std::array<Slot,4>& current,
    ncslot::FenceStatus f,std::span<const Completion> receipts,uint32_t cancelled){
    auto tx=classify_verify(gate.plan,f,receipts);
    uint32_t participants=0;
    for(const auto& seg:gate.plan.seg){
        unsigned i=seg.lease.slot;
        if(i>=4)return {Tx::Invalidate,0,0};
        participants|=1u<<i;
    }
    if(tx==Tx::Poison)return {tx,0,0}; // no reset until completion proof
    for(const auto& seg:gate.plan.seg){
        const auto& s=current[seg.lease.slot];
        if(s.owner!=gate.owner||s.rid!=seg.lease.rid||s.gen!=seg.lease.gen||s.next!=seg.pos0||
           s.limit!=gate.limit[seg.lease.slot])return {Tx::Invalidate,0,0};
           // Lease corruption: **do not reset a newly assigned request**.
           // Caller retires/poisons the whole shared batch; no safe replay.
    }
    if(tx!=Tx::Complete||(cancelled&~participants))return {Tx::Invalidate,0,participants};
    return {Tx::Complete,participants&~cancelled,cancelled};
}
// Actual 84ee8fdb Q4 storage widths; do NOT use the prospective fp16-only
// arena_layout() to size physical slots. Batch B must never own these buffers.
struct NativeBounds {
    uint64_t k_per_layer,v_per_layer,index_per_layer,conv,recurrent,rhist,chist,ring_kv_each,ring_scale_each;
};
inline std::optional<NativeBounds> bounds(uint32_t ctx,uint32_t ring){
    if(!ctx||ctx>262144||!ring||(ring&(ring-1))||ring>ctx)return {};
    return NativeBounds{uint64_t(ctx)*144,uint64_t(ctx)*144,uint64_t(ctx)*256,
        32ull*16896*3*4,32ull*196608*4,8ull*32*196608*4,8ull*32*16896*3*4,uint64_t(ring)*256,uint64_t(ring)*4};
}
} // namespace xsvstate
