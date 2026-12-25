// Actual descriptor capture contract only; no allocator/scheduler.
#pragma once
#include "nc_prefill_row_bank.hpp"
#include "nc_prefill_pool_contract.hpp"
namespace ncprefill {
struct BankRecord {
 uint64_t identity=0; Layout layout{};
 std::array<Identity,kCount> fields{};
 Inventory inventory()const{Inventory out;for(auto x:fields)if(x.object)out.push_back(x);return out;}
 bool operator==(const BankRecord&)const=default;
};
inline bool valid_record(const BankRecord& b){
 if(!b.identity||!canonical(b.layout)||b.identity!=b.fields[size_t(Field::Sa)].object)return false;
 for(size_t i=0;i<kCount;i++){
   const auto x=b.fields[i];const auto n=b.layout.bytes[i];
   if(n?(!valid(x)||x.bytes!=n):(x.object||x.base||x.bytes))return false;
 }
 return audit(b.inventory(),{});
}
template<class H>
BankRecord record(const Bank<H>& b){
 return {uint64_t(b.ids[size_t(Field::Sa)].object),b.geometry,b.ids};
}
// Exact exclusions from original NC_SLOT_MAIN/MTP/PROXY plus per-layer K/V/IK.
constexpr size_t kPermanentMain=15,kPermanentMtp=11,kPermanentProxy=13,kDsaLayers=8;
struct DsaRecord {uint32_t lid;Identity k,v,ik;};
struct PermanentRecord {
 std::array<Identity,kPermanentMain> main; // IDS LOGITS PV PI OUTTOK MCNT MCUR MOFF MMETA CONVALL RECALL PACC PML SMGRP SMMETA
 std::array<Identity,kPermanentMtp> mtp; // HROWS DLG IDSM MBUF DTOKS RHIST CHIST MTP_KC MTP_VC MTP_KS MTP_VS
 std::array<Identity,kPermanentProxy> proxy; // NC_SLOT_PROXY original order
 std::array<DsaRecord,kDsaLayers> dsa; // authoritative actual owner layer order
 Inventory extras; // actual additional writable handles not in above lists
};
struct PermanentGeometry {
 uint32_t configured_tmax=2048,physical_context=262144,gdp_layers=32,mtp_window=16384;
 bool mtp=true,proxy=true;
 uint32_t history_rows=8;
 bool compact_history_authorized=false; // separate reviewed P4 only; native S1/S2 always false
 bool operator==(const PermanentGeometry&)const=default;
};
struct PermanentLengths {
 std::array<uint64_t,kPermanentMain> main;
 std::array<uint64_t,kPermanentMtp> mtp;
 std::array<uint64_t,kPermanentProxy> proxy;
};
// Exact source geometry from alloc_scratch/alloc_fast/load_mtp, no
// inferred lengths or optional omission of existing persistent state.
inline std::optional<PermanentLengths> permanent_lengths(PermanentGeometry g){
 if(g.configured_tmax!=2048||g.physical_context!=262144||g.gdp_layers!=32||
    (g.mtp&&(g.mtp_window<1024||g.mtp_window>32768||
       (g.mtp_window&(g.mtp_window-1))))||(!g.mtp&&g.proxy)||
    (g.history_rows!=8&&(g.history_rows!=2||!g.compact_history_authorized)))return {};
 const uint64_t T=g.configured_tmax,W=g.mtp_window,G=g.gdp_layers,H=g.history_rows;
 PermanentLengths l{};
 l.main={T*4,8ull*262144*4,512*4,512*4,64,512*4,512*4,513*4,16,
    G*16896*3*4,G*196608*4,64ull*8*16*256*4,64ull*8*16*2*4,80*24,16};
 if(g.mtp)l.mtp={16*3072ull*4,32768*4,T*4,16,16*4,H*32*196608*4,
    H*32*16896*3*4,W*256,W*256,W*4,W*4};
 if(g.proxy)l.proxy={16896*4ull,528*48ull*32*16,528*48ull*32*4,3072*4,3072*2,
    96*4,528*4,528*4,528*4*4,528*4*4,16,512*4,512*4};
 return l;
}
inline std::optional<Inventory> permanent_inventory(const PermanentRecord& p,PermanentGeometry g,
    const std::array<uint32_t,kDsaLayers>& lids){
 const auto lengths=permanent_lengths(g);if(!lengths)return {};
 Inventory own;
 auto append=[&](const auto& items,const auto& expected){
    for(size_t i=0;i<items.size();i++){
       const auto x=items[i];const uint64_t bytes=expected[i];
       if(bytes){if(!valid(x)||x.bytes!=bytes)return false;own.push_back(x);}
       else if(x.object||x.base||x.bytes)return false;
    }
    return true;
 };
 if(!append(p.main,lengths->main)||!append(p.mtp,lengths->mtp)||!append(p.proxy,lengths->proxy))return {};
 for(size_t i=0;i<kDsaLayers;i++){
    const auto& d=p.dsa[i];const uint64_t ctx=g.physical_context;
    if(d.lid!=lids[i]||d.lid>=40||(i&&d.lid<=lids[i-1])||
       d.k.bytes!=ctx*144||d.v.bytes!=ctx*144||d.ik.bytes!=ctx*256||
       !valid(d.k)||!valid(d.v)||!valid(d.ik))return {};
    own.push_back(d.k);own.push_back(d.v);own.push_back(d.ik);
 }
 own.insert(own.end(),p.extras.begin(),p.extras.end());
 if(!audit(own,{}))return {};
 return own;
}
struct SlotRecord {
 unsigned slot;
 uint64_t owner,rid,generation;
 BankRecord small;
 PermanentRecord permanent;
 PermanentGeometry geometry;
 Inventory weights;
};
struct Registry {
 uint64_t owner;
 Inventory immutable;
 bool proxy_enabled=false,global_inventory_complete=false;
 std::array<uint32_t,kDsaLayers> dsa_layers{};
 Inventory global_mutable; // actual coordinator/vision GPU resources, if present
 std::array<SlotRecord,4> slots;
 std::array<std::optional<BankRecord>,4> large;
};
inline bool audit_registry(const Registry& r,const p1::Pool& p){
 if(!r.owner||p.poisoned()||!r.global_inventory_complete||r.immutable.empty()||!audit(r.immutable,{}))return false;
 Inventory all=r.immutable;
 auto add=[&](const Inventory& x){
    if(x.empty()||!audit(x,all))return false;
    all.insert(all.end(),x.begin(),x.end());return true;
 };
 for(unsigned i=0;i<4;i++){
    const auto& s=r.slots[i];
    const auto permanent=permanent_inventory(s.permanent,s.geometry,r.dsa_layers);
    if(s.slot!=i||s.owner!=r.owner||s.weights!=r.immutable||
       !valid_record(s.small)||s.small.layout.rows!=kPrivateRows||
       s.small.layout!=r.slots[0].small.layout||s.geometry!=r.slots[0].geometry||
       s.geometry.mtp!=s.small.layout.mtp||s.geometry.proxy!=r.proxy_enabled||
       s.geometry.physical_context!=s.small.layout.physical_context||!permanent||
       !add(*permanent)||!add(s.small.inventory()))return false;
 }
 for(unsigned i=0;i<4;i++){
    const auto& c=p.at(i);const auto& b=r.large[i];
    const bool exist=c.state!=p1::State::Absent&&c.state!=p1::State::Growing;
    if(exist!=b.has_value())return false;
    if(b&&(!valid_record(*b)||b->identity!=c.identity||b->layout.rows<=kPrivateRows||
           b->layout.physical_context!=r.slots[0].small.layout.physical_context||
           b->layout.mtp!=r.slots[0].small.layout.mtp||
           b->layout.mps_enabled!=r.slots[0].small.layout.mps_enabled||
           b->layout.mps_min_m!=r.slots[0].small.layout.mps_min_m||!add(b->inventory())))return false;
 }
 if(!r.global_mutable.empty()&&!add(r.global_mutable))return false;
 return true;
}
inline bool validate_binding(const Registry& r,const p1::Pool& p,unsigned cell,p1::Ticket t,
     const BankRecord& small,const BankRecord& borrowed){
 if(cell>=4||t.slot>=4||!audit_registry(r,p))return false;
 const auto& c=p.at(cell);const auto& s=r.slots[t.slot];
 return c.state==p1::State::Leased&&c.lease&&*c.lease==t&&r.large[cell]&&
    c.identity==borrowed.identity&&*r.large[cell]==borrowed&&s.small==small&&
    s.rid==t.rid&&s.generation==t.generation;
}
} // namespace ncprefill
