#pragma once
#include "nc_prefill_registry.hpp"
#include <iterator>

namespace ncprefill {
struct StaticPlan {
 unsigned banks;
 uint64_t initial,private_slot,small,full,owner_lazy,incremental,total,limit,reserve;
};
// Existing owner full bank is adopted as bank#0, not copied. Start bytes
// already include owner full row allocations except separately charged MPS lazy.
inline std::optional<StaticPlan> static_plan(unsigned banks,uint64_t initial,uint64_t old_full_slot,
    uint64_t owner_lazy,uint64_t small,uint64_t full,uint64_t cap,uint64_t recommended,uint64_t reserve){
 if(!p1::valid_count(banks)||!initial||!small||!full||small>=full||old_full_slot<full||
    cap!=85*ncslot::GIB||reserve<10*ncslot::GIB||!recommended||owner_lazy>full)return {};
 uint64_t inc=owner_lazy,private_slot=old_full_slot-full;
 for(unsigned i=0;i<3;i++)if(!ncslot::add(inc,private_slot,inc))return {};
 for(unsigned i=0;i<4;i++)if(!ncslot::add(inc,small,inc))return {};
 for(unsigned i=1;i<banks;i++)if(!ncslot::add(inc,full,inc))return {};
 uint64_t total=0;
 if(!ncslot::add(initial,inc,total)||!ncslot::add(total,reserve,total)||total>std::min(cap,recommended))return {};
 return StaticPlan{banks,initial,private_slot,small,full,owner_lazy,inc,total,std::min(cap,recommended),reserve};
}
inline bool actual_static_admitted(const StaticPlan& s,uint64_t actual){
 uint64_t with_reserve=0;
 return actual>=s.initial&&actual-s.initial<=s.incremental&&
   ncslot::add(actual,s.reserve,with_reserve)&&with_reserve<=s.limit;
}
// Exact residency-set identity difference; no physical free claim. Native
// caller validates actual MTL allAllocations immediately before and after commit.
using ObjectIDs=std::vector<uintptr_t>;
inline bool sorted_unique(ObjectIDs& ids){
 std::sort(ids.begin(),ids.end());
 return (ids.empty()||ids.front()!=0)&&std::adjacent_find(ids.begin(),ids.end())==ids.end();
}
inline std::optional<ObjectIDs> residency_transition(ObjectIDs before,ObjectIDs remove,ObjectIDs add){
 if(!sorted_unique(before)||!sorted_unique(remove)||!sorted_unique(add))return {};
 for(auto x:remove){
   if(!std::binary_search(before.begin(),before.end(),x))return {};
 }
 for(auto x:add){
   if(std::binary_search(before.begin(),before.end(),x))return {};
 }
 ObjectIDs out;
 std::set_difference(before.begin(),before.end(),remove.begin(),remove.end(),std::back_inserter(out));
 out.insert(out.end(),add.begin(),add.end());
 if(!sorted_unique(out))return {};
 return out;
}
} // namespace ncprefill
