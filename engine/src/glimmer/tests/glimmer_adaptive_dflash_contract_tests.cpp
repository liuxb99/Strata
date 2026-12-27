#include "glimmer_adaptive_dflash_contract.hpp"
#include <cstdlib>
#include <cstdio>
using namespace strata::glimmer;
static int n=0;
#define CHECK(x) do{++n;if(!(x)){std::fprintf(stderr,"FAIL line %d\n",__LINE__);std::exit(1);}}while(0)
static AdaptiveStart start(uint64_t epoch=1,int64_t p=4096,int64_t cap=262144){
    AdaptiveStart s; s.enabled=s.greedy=s.solo=true;s.epoch=epoch;s.profile_id=s.reference_profile_id=7;s.off_ns_per_token=42000000;s.position=p;s.context=cap;s.taps={epoch,1,std::max<int64_t>(0,p-2048),p};return s;
}
static AdaptiveReceipt receipt(AdaptivePlan p,int accepted,uint64_t ns,uint64_t fence,bool terminal=false,int retained=0){
    AdaptiveReceipt r;r.plan=p;r.offered=p.k;r.accepted=accepted;r.retained=retained?retained:accepted+1;r.committed_rows=r.retained;r.elapsed_ns=ns;r.fence=fence;r.terminal=terminal;
    if(p.action!=AdaptiveAction::PlainNoTaps){int64_t end=p.position+r.retained;r.taps={p.epoch,fence,std::max<int64_t>(0,end-2048),end};}return r;
}
static void explore(AdaptiveDFlashContract& a,int64_t& remaining,uint64_t& fence,bool winner){
    CHECK(a.begin(start()));
    for(int k:AdaptiveDFlashContract::ks)for(int i=0;i<4;++i){
        auto p=a.next(remaining);CHECK(p.k==k&&p.measured);CHECK(p.action==(k?AdaptiveAction::Draft:AdaptiveAction::KeepTaps));
        // clear actual negative cost despite positive acceptance; one chosen arm
        // has retained-token advantage under both baseline measurements.
        int accept=k?1:0;uint64_t ns=k?100000000:50000000;
        if(winner&&k==7){accept=3;ns=100000000;}
        auto r=receipt(p,accept,ns,++fence);CHECK(a.observe(r));remaining-=r.retained;
    }
}
int main(){
    bool enabled=true;CHECK(parse_adaptive_dflash_flag(nullptr,enabled)&&!enabled);CHECK(parse_adaptive_dflash_flag("0",enabled)&&!enabled);CHECK(parse_adaptive_dflash_flag("1",enabled)&&enabled);CHECK(!parse_adaptive_dflash_flag("",enabled)&&!enabled);CHECK(!parse_adaptive_dflash_flag("01",enabled));
    for(int mode=0;mode<5;++mode){AdaptiveDFlashContract a;auto s=start();if(mode==0)s.enabled=false;if(mode==1)s.greedy=false;if(mode==2)s.suffix=true;if(mode==3)s.penalties=true;if(mode==4)s.solo=false;CHECK(a.begin(s));CHECK(!a.armed());CHECK(a.next(100).action==AdaptiveAction::Stock);CHECK(a.close_idle());}
    for(int mode=0;mode<5;++mode){AdaptiveDFlashContract a;auto s=start();if(mode==0)s.reference_profile_id=9;if(mode==1)s.off_ns_per_token=0;if(mode==2)s.taps.begin++;if(mode==3)s.taps.epoch=2;if(mode==4)s.taps.fence=0;CHECK(a.begin(s));CHECK(a.next(100).action==AdaptiveAction::Stock);CHECK(a.close_idle());}
    {AdaptiveDFlashContract a;int64_t r=800;uint64_t f=1;explore(a,r,f,false);CHECK(a.plain_latched());auto p=a.next(r);CHECK(p.action==AdaptiveAction::PlainNoTaps);auto rr=receipt(p,0,42000000,++f);CHECK(a.observe(rr));--r;CHECK(a.next(r).action==AdaptiveAction::PlainNoTaps);CHECK(!a.begin(start(2)));}
    {AdaptiveDFlashContract a;int64_t r=800;uint64_t f=1;explore(a,r,f,true);CHECK(!a.plain_latched());for(int i=0;i<4;++i){auto p=a.next(r);CHECK(p.k==7&&p.action==AdaptiveAction::Draft);auto rr=receipt(p,0,100000000,++f);CHECK(a.observe(rr));--r;}CHECK(a.plain_latched());auto p=a.next(r);CHECK(p.action==AdaptiveAction::PlainNoTaps);CHECK(a.cancel_after_fence(p,++f));CHECK(!a.begin(start(1)));auto s=start(2);s.taps={};CHECK(a.begin(s));CHECK(a.next(100).action==AdaptiveAction::Stock);}
    {AdaptiveDFlashContract a;CHECK(a.begin(start(1,100,120)));uint64_t f=1;for(int i=0;i<4;++i){auto p=a.next(100-i);CHECK(p.action==AdaptiveAction::KeepTaps);CHECK(a.observe(receipt(p,0,40000000,++f)));}auto p=a.next(96);CHECK(p.action==AdaptiveAction::Draft&&p.k==4);CHECK(a.observe(receipt(p,0,100000000,++f)));p=a.next(95);CHECK(p.action==AdaptiveAction::KeepTaps&&!p.measured);CHECK(a.observe(receipt(p,0,40000000,++f)));}
    for(int mode=0;mode<10;++mode){AdaptiveDFlashContract a;CHECK(a.begin(start()));auto p=a.next(100);auto r=receipt(p,0,40000000,2);if(mode==0)r.plan.ticket++;if(mode==1)r.plan.epoch++;if(mode==2)r.fence=1;if(mode==3)r.elapsed_ns=0;if(mode==4)r.elapsed_ns=AdaptiveDFlashContract::max_elapsed_ns+1;if(mode==5)r.retained=2;if(mode==6)r.committed_rows=2;if(mode==7)r.taps.end--;if(mode==8)r.taps.begin++;if(mode==9)r.accepted=1;CHECK(!a.observe(r)&&a.poisoned());CHECK(a.next(100).action==AdaptiveAction::Hold);CHECK(!a.begin(start(2)));}
    {AdaptiveDFlashContract a;CHECK(a.begin(start()));auto p=a.next(1);CHECK(a.observe(receipt(p,0,40000000,2,true)));CHECK(!a.armed());CHECK(a.begin(start(2)));p=a.next(20);CHECK(a.observe(receipt(p,0,40000000,2)));CHECK(a.next(20).action==AdaptiveAction::Hold);CHECK(a.poisoned());}
    std::printf("Adaptive contract %d assertions PASS\n",n);
}
