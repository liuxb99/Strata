// P1 active-mode prerequisite: actual GPU VA records including opaque private
// Q8 head resources. No second scheduler, authority, allocation or GPU work.
#pragma once
#include "nc_prefill_native_lease.hpp"
#include <limits>
namespace ncprefill {
enum class Storage { Shared, Private };
struct GpuBuffer {
 uintptr_t object=0,host_base=0,device=0;
 uint64_t gpu_base=0,length=0,allocated=0;
 Storage storage=Storage::Shared;
 bool operator==(const GpuBuffer&)const=default;
};
inline bool valid_gpu(GpuBuffer x){
 return x.object&&x.device&&x.gpu_base&&x.length&&x.allocated>=x.length&&x.allocated<=UINT64_MAX-x.gpu_base&&
   (x.storage==Storage::Shared?(x.host_base&&x.length<=UINTPTR_MAX-x.host_base):
    (x.storage==Storage::Private&&!x.host_base));
}
inline bool distinct_gpu(GpuBuffer a,GpuBuffer b){
 return valid_gpu(a)&&valid_gpu(b)&&a.device==b.device&&a.object!=b.object&&
   // Conservative full driver-allocation extent as well as logical length.
   // If driver accounting overstates a VA span, deny rather than assume.
   (a.gpu_base+a.allocated<=b.gpu_base||b.gpu_base+b.allocated<=a.gpu_base)&&
   (!(a.host_base&&b.host_base)||a.host_base+a.length<=b.host_base||b.host_base+b.length<=a.host_base);
}
inline std::optional<Inventory> frozen_shared_inventory(const Registry& r,const p1::Pool& p){
 if(!audit_registry(r,p))return {};
 Inventory out=r.immutable;
 auto add=[&](const Inventory& xs){out.insert(out.end(),xs.begin(),xs.end());};
 for(unsigned i=0;i<4;i++){
   auto permanent=permanent_inventory(r.slots[i].permanent,r.slots[i].geometry,r.dsa_layers);
   if(!permanent)return {};
   add(*permanent);add(r.slots[i].small.inventory());
 }
 for(const auto& b:r.large)if(b)add(b->inventory());
 add(r.global_mutable);
 return audit(out,{})?std::optional<Inventory>(std::move(out)):std::nullopt;
}
constexpr uint64_t kHeadInput=4ull*3072*4,kHeadOutput=4ull*262144*4;
constexpr uint64_t kVisionBudget=2*ncslot::GIB;
struct VisionBudgetSnapshot {
 uintptr_t pool=0; uint64_t budget=0,retained=0; bool cpu=false,staged=false,q8=false;
 bool operator==(const VisionBudgetSnapshot&)const=default;
};
inline bool valid_vision(VisionBudgetSnapshot s,bool initial=false){
 return s.pool&&s.budget==kVisionBudget&&s.retained<=s.budget&&s.cpu&&s.staged&&s.q8&&(!initial||!s.retained);
}
struct GlobalGpuInventory {
 uintptr_t device=0,head_queue=0;
 std::vector<GpuBuffer> shared;
 GpuBuffer head_x{},head_y{};
 VisionBudgetSnapshot vision{};
};
inline bool audit_global(const Registry& r,const p1::Pool& p,const GlobalGpuInventory& g,bool initial=true){
 const auto expected=frozen_shared_inventory(r,p);
 if(!expected||!g.device||!g.head_queue||!valid_vision(g.vision,initial)||g.shared.size()!=expected->size()||
   g.head_x.storage!=Storage::Private||g.head_y.storage!=Storage::Private||
   g.head_x.length!=kHeadInput||g.head_y.length!=kHeadOutput)return false;
 // Exact one-to-one typed shared records. VA ranges must be disjoint across
 // ALL slots/banks/immutable mappings AND opaque private native resources.
 std::vector<GpuBuffer> all=g.shared;all.push_back(g.head_x);all.push_back(g.head_y);
 for(size_t i=0;i<all.size();i++){
   if(!valid_gpu(all[i])||all[i].device!=g.device)return false;
   for(size_t j=0;j<i;j++)if(!distinct_gpu(all[i],all[j]))return false;
 }
 for(const auto& id:*expected){
   size_t matches=0;
   for(const auto& x:g.shared)if(x.storage==Storage::Shared&&x.object==id.object&&x.host_base==id.base&&x.length==id.bytes)++matches;
   if(matches!=1)return false;
 }
 return true;
}
inline bool cap_with_global(uint64_t allocated_after,uint64_t limit,VisionBudgetSnapshot v){
 // Same original 8 GiB service reserve + exact single 2 GiB CPU vision budget.
 // Head buffers are already included in actual allocated_after; don't add
 // them or retained rows again.
 uint64_t reserve=0,total=0;
 return valid_vision(v)&&limit&&limit<=85*ncslot::GIB&&
   ncslot::add(8*ncslot::GIB,v.budget,reserve)&&ncslot::add(allocated_after,reserve,total)&&total<=limit;
}
// Evidence-only observer of the EXISTING single CPU Vision stage and atomic
// VisionRetained budget. No independent reserve, allocator or scheduler.
struct VisionStageReceipt {
 VisionBudgetSnapshot before;
 uint64_t rid=0,available=0;
 bool completed=false,invalid=false;
 bool begin(VisionBudgetSnapshot s,uint64_t request,uint64_t actual_available){
   if(rid||!valid_vision(s)||!request||actual_available!=s.budget-s.retained||!actual_available){invalid=true;return false;}
   before=s;rid=request;available=actual_available;return true;
 }
 bool finish(VisionBudgetSnapshot s,uint64_t request,uint64_t actual_lease,uint64_t actual_vector_bytes,bool cpu_joined){
    if(invalid||completed||!rid||rid!=request||!valid_vision(s)||s.pool!=before.pool||
      !cpu_joined||!actual_lease||actual_lease!=actual_vector_bytes||actual_lease>available||actual_lease>s.retained||
      s.retained>before.retained+actual_lease){invalid=true;return false;}
    // Existing active payloads may release while the CPU worker encodes,
    // but only the sole stage worker can admit newly held rows.
    completed=true;return true;
 }
 bool cancel_joined(VisionBudgetSnapshot s,uint64_t request,bool cpu_joined){
    if(invalid||completed||!rid||rid!=request||!valid_vision(s)||s.pool!=before.pool||
       !cpu_joined||s.retained>before.retained){invalid=true;return false;}
    completed=true;return true;
 }
};
// Existing staged payload proof, never owns/releases the actual payload.
// The caller holds the original dispatcher m; transitions coincide with the
// exact existing unique_ptr move/reset and VisionRowsLease release.
enum class PayloadPhase { Pending, Handed, Worker, Released, Retired };
struct PayloadReceipt {
 uint64_t rid,seq,bytes;uintptr_t object; unsigned slot=4;uint64_t generation=0;
 PayloadPhase phase=PayloadPhase::Pending;
 bool valid()const{return rid&&seq&&bytes&&object;}
 bool hand(uint64_t r,uint64_t event,uintptr_t o,uint64_t b,unsigned s,uint64_t gen){
   if(!valid()||phase!=PayloadPhase::Pending||r!=rid||event<=seq||o!=object||b!=bytes||s>=4||!gen)return false;
   slot=s;generation=gen;seq=event;phase=PayloadPhase::Handed;return true;
 }
 bool worker(uint64_t r,uint64_t event,uintptr_t o,uint64_t b,unsigned s,uint64_t gen){
   if(phase!=PayloadPhase::Handed||r!=rid||event!=seq||o!=object||b!=bytes||s!=slot||gen!=generation)return false;
   phase=PayloadPhase::Worker;return true;
 }
 bool release(uint64_t r,uint64_t event,uintptr_t o,uint64_t remaining,unsigned s,uint64_t gen,bool rows_empty){
   if(phase!=PayloadPhase::Worker||r!=rid||event<=seq||o!=object||remaining||s!=slot||gen!=generation||!rows_empty)return false;
   phase=PayloadPhase::Released;seq=event;return true;
 }
 bool retire(uint64_t r,uintptr_t o,uint64_t b,bool reset_actual){
   if(phase!=PayloadPhase::Pending||r!=rid||o!=object||b!=bytes||!reset_actual)return false;
   phase=PayloadPhase::Retired;return true;
 }
};
enum class HeadStage { Local, Gather, Project, Scatter };
struct HeadGroup {bool shared=false;uint32_t rows=0;};
struct HeadEvent {unsigned group;HeadStage stage;uintptr_t cb,queue; p1::Fence fence;uint32_t rows;uintptr_t head_x,head_y;};
class HeadFenceProof {
 std::array<HeadGroup,4> groups_{};unsigned n_=0,group_=0,part_=0,count_=0;
 std::array<uintptr_t,12> callbacks_{};
 uint64_t batch_=0;uintptr_t queue_=0,x_=0,y_=0;bool poison_=false;
public:
 bool begin(uint64_t seq,uintptr_t queue,GpuBuffer x,GpuBuffer y,const std::vector<HeadGroup>& groups){
    if(batch_||!seq||!queue||!distinct_gpu(x,y)||x.storage!=Storage::Private||y.storage!=Storage::Private||
       x.length!=kHeadInput||y.length!=kHeadOutput||groups.empty()||groups.size()>4){poison_=true;return false;}
    for(unsigned i=0;i<groups.size();i++){
      if(!groups[i].rows||groups[i].rows>4){poison_=true;return false;}groups_[i]=groups[i];
    }
    batch_=seq;queue_=queue;x_=x.object;y_=y.object;n_=unsigned(groups.size());return true;
 }
 bool record(uint64_t seq,HeadEvent e){
    if(poison_||!batch_||seq!=batch_||group_>=n_||count_>=callbacks_.size()||e.group!=group_||
       !e.cb||e.queue!=queue_||e.fence!=p1::Fence::Complete||e.rows!=groups_[group_].rows){poison_=true;return false;}
    for(unsigned i=0;i<count_;i++)if(callbacks_[i]==e.cb){poison_=true;return false;}
    const bool sh=groups_[group_].shared;
    const HeadStage wanted=!sh?HeadStage::Local:part_==0?HeadStage::Gather:part_==1?HeadStage::Project:HeadStage::Scatter;
    const uintptr_t wx=(wanted==HeadStage::Gather||wanted==HeadStage::Project)?x_:0;
    const uintptr_t wy=(wanted==HeadStage::Project||wanted==HeadStage::Scatter)?y_:0;
    if(e.stage!=wanted||e.head_x!=wx||e.head_y!=wy){poison_=true;return false;}
    callbacks_[count_++]=e.cb;
    if(!sh||part_==2){++group_;part_=0;}else ++part_;
    return true;
 }
 bool complete()const{return !poison_&&batch_&&group_==n_;}
 bool poisoned()const{return poison_;}
 unsigned events()const{return count_;}
 uint64_t sequence()const{return batch_;}
};
} // namespace ncprefill
