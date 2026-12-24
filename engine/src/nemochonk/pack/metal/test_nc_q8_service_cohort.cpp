#include "nc_q8_service_cohort.hpp"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
using namespace ncslot;
int main(){
 std::atomic<unsigned> batches{0},maxn{0};
 Q8Cohort c(4,std::chrono::milliseconds(10),[&](const std::vector<CohortRow>&r){
   ++batches;maxn=std::max(maxn.load(),unsigned(r.size()));unsigned seen=0;for(auto x:r){assert(!(seen&(1u<<x.lease.slot)));seen|=1u<<x.lease.slot;}return CohortFence::Complete;});
 std::array<CohortLease,4> l{};for(unsigned i=0;i<4;i++)l[i]=*c.begin(i,10+i);
 assert(!c.multiple_eligible());assert(c.eligible(l[0],true));assert(!c.multiple_eligible());
 assert(c.eligible(l[1],true));assert(c.multiple_eligible());
 std::vector<std::future<CohortStatus>> futures;
 for(unsigned i=0;i<4;i++)futures.push_back(std::async(std::launch::async,[&,i]{return c.submit({l[i],100+i,10+i});}));
 for(unsigned i=0;i<4;i++){assert(futures[i].get()==CohortStatus::Projected);assert(c.commit({l[i],100+i,10+i}));assert(!c.commit({l[i],100+i,10+i}));}
 assert(maxn==4);
 assert(c.submit({l[0],101,11})==CohortStatus::Projected);assert(c.commit({l[0],101,11}));assert(batches==2);
 assert(c.submit({l[0],110,11})==CohortStatus::Rejected);
 c.cancel(1,11);assert(c.submit({l[1],102,11})==CohortStatus::Cancelled);
 for(unsigned i=0;i<4;i++)assert(c.finish(i,10+i));
 auto fresh=*c.begin(0,99);assert(fresh.generation!=l[0].generation);assert(c.submit({l[0],102,1})==CohortStatus::Cancelled);
 c.cancel(0,99);assert(c.finish(0,99));
 // Cancellation while batch callback is in flight, completion must NOT commit.
 std::promise<void> started,release;auto rel=release.get_future();
 Q8Cohort d(4,std::chrono::microseconds(0),[&](const auto&){started.set_value();rel.wait();return CohortFence::Complete;});
 auto dl=*d.begin(1,42);auto df=std::async(std::launch::async,[&]{return d.submit({dl,8,3});});
 started.get_future().wait();d.cancel(1,42);release.set_value();
 assert(df.get()==CohortStatus::Cancelled);assert(!d.commit({dl,8,3}));assert(d.finish(1,42));
 for(auto f:{CohortFence::Error,CohortFence::Unknown}){
   Q8Cohort e(4,std::chrono::microseconds(0),[&](const auto&){return f;});auto t=*e.begin(0,70);
   assert(e.submit({t,1,5})==(f==CohortFence::Error?CohortStatus::ErrorFenced:CohortStatus::Poisoned));assert(!e.commit({t,1,5}));
   assert(e.finish(0,70)==(f==CohortFence::Error));
 }
 // Ragged verify groups: 4xT2 -> 2 NT4, 4xT3 -> 3 NT4, 4xT4 no reduction.
 for(unsigned t=1;t<=4;t++){
    std::vector<CohortRow> rows;for(unsigned i=0;i<4;i++)rows.push_back({l[i],100+i,10+i,t});
    auto groups=pack_cohort_heads(rows);assert(groups.size()==t);
    unsigned seen=0;for(auto&g:groups){assert(!g.empty()&&g.size()<=4);for(auto x:g){unsigned bit=1u<<(x.request*4+x.local_row);assert(!(seen&bit));seen|=bit;assert(x.local_row<t);}}
    for(unsigned i=0;i<4;i++)for(unsigned j=0;j<t;j++)assert(seen&(1u<<(i*4+j)));
 }
 Q8Cohort verify(4,std::chrono::microseconds(0),[](const auto&){return CohortFence::Complete;});
 auto v=*verify.begin(0,77);
 assert(verify.submit({v,100,13,4})==CohortStatus::Projected);assert(!verify.commit({v,100,13,4},2));assert(!verify.preclaim_verify({v,101,13,4},false));assert(verify.preclaim_verify({v,100,13,4},false));assert(!verify.commit({v,100,13,4},5));assert(verify.commit({v,100,13,4},2));
 assert(verify.submit({v,104,14,2})==CohortStatus::Rejected);assert(verify.submit({v,102,14,2})==CohortStatus::Projected);
 assert(verify.preclaim_verify({v,102,14,2},false));assert(verify.commit({v,102,14,2},1));assert(verify.finish(0,77));
 // Exhaust every 4-slot ragged shape: 256 shapes, no padding, no duplication,
 // preserve original grouping if no head-dispatch savings.
 unsigned shapes=0,savings=0;
 for(unsigned a=1;a<=4;a++)for(unsigned b=1;b<=4;b++)for(unsigned c=1;c<=4;c++)for(unsigned d=1;d<=4;d++){
    const unsigned lengths[]={a,b,c,d};std::vector<CohortRow> rows;
    for(unsigned i=0;i<4;i++)rows.push_back({l[i],100+i,10+i,lengths[i]});
    const auto groups=pack_cohort_heads(rows);const unsigned total=a+b+c+d,minimum=(total+3)/4;
    assert(groups.size()==std::min(4u,minimum));unsigned seen=0,n=0;
    for(auto&g:groups){assert(!g.empty()&&g.size()<=4);for(auto x:g){assert(x.request<4&&x.local_row<lengths[x.request]);unsigned bit=1u<<(x.request*4+x.local_row);assert(!(seen&bit));seen|=bit;n++;}}
    assert(n==total);if(groups.size()<4)savings++;else for(unsigned i=0;i<4;i++)assert(groups[i].size()==lengths[i]);
    shapes++;
 }
 assert(shapes==256);
 // Four independent variable acceptance advances of 1/2/3/4. Local depth3
 // bypass does not call shared callback or advance a rejected prefix.
 std::atomic<unsigned> calls{0};
 Q8Cohort v4(4,std::chrono::milliseconds(10),[&](const auto& rows){++calls;assert(rows.size()<=4);return CohortFence::Complete;});
 std::array<CohortLease,4> lv{};for(unsigned i=0;i<4;i++)lv[i]=*v4.begin(i,200+i);
 std::vector<std::future<CohortStatus>> vf;
 for(unsigned i=0;i<4;i++)vf.push_back(std::async(std::launch::async,[&,i]{return v4.submit({lv[i],100+i,30+i,4});}));
 for(unsigned i=0;i<4;i++){assert(vf[i].get()==CohortStatus::Projected);assert(v4.preclaim_verify({lv[i],100+i,30+i,4},false));assert(v4.commit({lv[i],100+i,30+i,4},i+1));}
 unsigned before=calls;
 for(unsigned i=0;i<4;i++){assert(v4.advance_local(lv[i],101+2*i,1));assert(!v4.advance_local(lv[i],101+2*i,1));}
 assert(calls==before);for(unsigned i=0;i<4;i++)assert(v4.finish(i,200+i));
 // STOP after projection fence, before publication; exact one row has completed
 // native work but no accepted/committed token. Can finish only after cancel.
 std::atomic<unsigned> performed{0};
 Q8Cohort f4(4,std::chrono::microseconds(0),[&](const auto& rows){performed+=rows.size();return CohortFence::Complete;});
 auto fl=*f4.begin(2,909);assert(f4.submit({fl,5,12,2})==CohortStatus::Projected);
 assert(!f4.finish(2,909));assert(f4.preclaim_verify({fl,5,12,2},false));f4.cancel(2,909);assert(!f4.commit({fl,5,12,2},1));assert(f4.finish(2,909));assert(performed==1);
 // Strong immutable main-head capture contract (CPU analog; actual native source
 // captures strong MTLBuffer const head_weight before workers, no owner read).
 int mutable_owner=11;const int captured_main=mutable_owner;
 Q8Cohort stable(4,std::chrono::microseconds(0),[captured_main,&mutable_owner](const auto&){assert(captured_main==11&&mutable_owner==22);return CohortFence::Complete;});
 mutable_owner=22;auto sl=*stable.begin(1,999);assert(stable.submit({sl,5,12})==CohortStatus::Projected);
 assert(stable.commit({sl,5,12})&&stable.finish(1,999));
 auto loc=*stable.begin(0,1000);assert(stable.preclaim_verify({loc,9,1,1},true));assert(stable.commit({loc,9,1,1},1));assert(stable.finish(0,1000));
 std::cout<<"ragged_shapes="<<shapes<<" reduced_dispatch_shapes="<<savings<<" no_padding=1 variable_accepted=4 strong_capture_cpu_analog=1\n";
 std::cout<<"PASS coordinator 4-row singleton, duplicate commit, position mismatch, stale generation, pre/post-submit cancel, error and poison; CPU only\n";
}
