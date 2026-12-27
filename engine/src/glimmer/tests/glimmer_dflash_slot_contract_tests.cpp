#include "glimmer_dflash_slot_contract.hpp"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
using namespace strata::glimmer;
static int checks=0;
#define CHECK(x) do { ++checks; if(!(x)){std::fprintf(stderr,"FAIL L%d: %s\n",__LINE__,#x);return 1;} } while(0)
int main(){
    DFlash4RingGeometry g{4,2064,262144};
    CHECK(g.valid());size_t n=0;CHECK(g.layer_side_bytes(n));CHECK(n==4ULL*2064*2048);
    for(int s=0;s<4;s++){
        size_t a,b,off,last;
        CHECK(g.slot_byte_range(s,a,b));CHECK(b-a==2064ULL*2048);
        CHECK(a==size_t(s)*2064*2048);
        CHECK(g.token_byte_offset(s,0,off)&&off==a);
        CHECK(g.token_byte_offset(s,2063,last)&&last+2048==b);
        CHECK(g.token_byte_offset(s,2064,off)&&off==a);
        CHECK(g.token_byte_offset(s,262143,off)&&off>=a&&off+2048<=b);
        CHECK(!g.token_byte_offset(s,262144,off));
    }
    size_t a,b;CHECK(!g.slot_byte_range(-1,a,b));CHECK(!g.slot_byte_range(4,a,b));
    CHECK(!(DFlash4RingGeometry{4,2063,262144}.valid()));
    CHECK(!(DFlash4RingGeometry{5,2064,262144}.valid()));
    CHECK(!(DFlash4RingGeometry{4,2064,1048577}.valid()));
    DFlash4SlotLedger x(g);DFlash4SlotSnapshot s0,s1,s2,s3;
    CHECK(!x.admit(0,1,2040,1,2040,1)); // missing oldest tap
    CHECK(!x.admit(0,1,2040,0,2039,1)); // missing newest tap
    CHECK(x.admit(0,1,2040,0,2040,1));
    CHECK(x.admit(1,7,8000,5952,8000,2));
    CHECK(x.admit(2,3,2064,16,2064,3));
    CHECK(x.admit(3,11,262134,260086,262134,4));
    CHECK(!x.admit(0,2,2040,0,2040,5));
    int64_t lo=0,hi=0;
    CHECK(x.committed_range(0,1,lo,hi)&&lo==0&&hi==2040);
    CHECK(x.committed_range(1,7,lo,hi)&&lo==5952&&hi==8000);
    DFlash4Reservation p0,p1,p2,p3,bad;
    CHECK(x.reserve(0,1,2040,16,p0));CHECK(p0.begin==2040&&p0.physical_end==2056);
    CHECK(x.reserve(1,7,8000,8,p1));CHECK(p1.physical_end==8016);
    CHECK(x.reserve(2,3,2064,5,p2));CHECK(p2.physical_end==2080);
    // Actual physical 16-row scratch is bounded even if target verify W=5.
    CHECK(!x.reserve(3,11,262134,5,p3));
    CHECK(!x.reserve(0,1,2040,16,bad));CHECK(!x.reserve(1,6,8000,8,bad));
    CHECK(x.snapshot(0,s0)&&s0.pending&&s0.committed_end==2040&&s0.physical_oldest==0);
    CHECK(x.snapshot(1,s1)&&s1.pending&&s1.committed_end==8000&&s1.physical_oldest==5952);
    CHECK(x.snapshot(2,s2)&&s2.pending&&s2.committed_end==2064&&s2.physical_oldest==16);
    CHECK(x.snapshot(3,s3)&&!s3.pending&&s3.committed_end==262134);
    CHECK(x.committed_range(2,3,lo,hi)&&lo==16&&hi==2064); // temporary suffix not visible
    bad=p1;bad.slot=0;CHECK(!x.commit_after_taps(bad,3,2,2,5));
    bad=p1;bad.physical_end++;CHECK(!x.commit_after_taps(bad,3,2,2,5));
    CHECK(!x.commit_after_taps(p1,8,1,1,5));CHECK(!x.commit_after_taps(p1,0,2,2,5));
    CHECK(!x.commit_after_taps(p1,3,2,1,5));CHECK(!x.commit_after_taps(p1,3,2,2,2));
    // Early STOP/length retaining only 2 (even though accepted+anchor=4).
    CHECK(x.commit_after_taps(p1,3,2,2,5));
    CHECK(x.committed_range(1,7,lo,hi)&&lo==5954&&hi==8002);
    CHECK(!x.commit_after_taps(p1,3,2,2,6)); // replayed reservation
    CHECK(x.snapshot(0,s0)&&s0.pending&&s0.committed_end==2040);
    CHECK(!x.abort_after_fence(p0,1));CHECK(x.abort_after_fence(p0,6));
    CHECK(x.committed_range(0,1,lo,hi)&&lo==0&&hi==2040);
    CHECK(x.rewind_committed(1,7,8000));CHECK(!x.rewind_committed(1,7,7999));
    CHECK(x.reserve(1,7,8000,9,p1));CHECK(p1.id>p2.id);
    CHECK(x.commit_after_taps(p1,0,1,1,7)); // all draft rejected, anchor committed
    CHECK(x.committed_range(1,7,lo,hi)&&lo==5953&&hi==8001);
    CHECK(x.cancel(2,3));CHECK(x.snapshot(2,s2)&&s2.draining&&s2.pending);
    CHECK(!x.commit_after_taps(p2,1,2,2,8));CHECK(!x.abort_after_fence(p2,8));
    CHECK(!x.admit(2,4,10,0,10,8));CHECK(!x.finish_cancel_after_fence(p2,3));
    CHECK(x.finish_cancel_after_fence(p2,8));
    CHECK(!x.admit(2,3,10,0,10,9));CHECK(!x.admit(2,4,10,0,10,8));
    CHECK(x.admit(2,4,10,0,10,9));CHECK(!x.finish_cancel_after_fence(p2,10));
    CHECK(x.committed_range(2,4,lo,hi)&&lo==0&&hi==10);
    CHECK(x.cancel(2,4));CHECK(!x.committed_range(2,4,lo,hi));
    CHECK(x.admit(2,5,17,0,17,10));
    // Identical slot-local epoch, position and verify width must still
    // identify different reservations. Retagging slot in receipt is stale,
    // not a valid cross-slot ownership proof.
    DFlash4SlotLedger identical(g);DFlash4Reservation u,v;
    CHECK(identical.admit(0,1,2048,0,2048,1));
    CHECK(identical.admit(1,1,2048,0,2048,1));
    CHECK(identical.reserve(0,1,2048,16,u));
    CHECK(identical.reserve(1,1,2048,16,v));
    CHECK(u.id!=v.id);auto forged=u;forged.slot=1;
    CHECK(!identical.commit_after_taps(forged,0,1,1,2));
    CHECK(identical.commit_after_taps(v,0,1,1,2));
    CHECK(identical.abort_after_fence(u,2));
    // Exhaustively cover proposal/accept/retained geometry for all widths
    // across multiple physical ring wraps, isolated fresh CPU ledgers.
    for(int width:{5,8,9,16}) for(int acc=0;acc<width;acc++) for(int kept=1;kept<=acc+1;kept++){
        DFlash4SlotLedger y(g);uint64_t fence=1;int64_t pos=2060;
        CHECK(y.admit(0,1,pos,12,pos,fence));
        CHECK(y.admit(1,1,7,0,7,fence));
        for(int round=0;round<3;round++){
            DFlash4Reservation z;CHECK(y.reserve(0,1,pos,width,z));
            CHECK(y.commit_after_taps(z,acc,kept,kept,++fence));pos+=kept;
            CHECK(y.committed_range(0,1,lo,hi)&&lo==pos-2048&&hi==pos);
            CHECK(y.committed_range(1,1,lo,hi)&&lo==0&&hi==7);
        }
    }
    // Default-off native scaffold admission bookkeeping cannot create a
    // draft epoch, ring-valid tap state or active DFlash session.
    bool enabled=true;
    CHECK(parse_dflash_slot_scaffold_flag(nullptr,enabled)&&!enabled);
    CHECK(parse_dflash_slot_scaffold_flag("0",enabled)&&!enabled);
    CHECK(parse_dflash_slot_scaffold_flag("1",enabled)&&enabled);
    CHECK(!parse_dflash_slot_scaffold_flag("",enabled)&&!enabled);
    CHECK(!parse_dflash_slot_scaffold_flag("true",enabled)&&!enabled);
    CHECK(!parse_dflash_slot_scaffold_flag("10",enabled)&&!enabled);
    DFlash4SlotScaffold scaffold(g);CHECK(scaffold.valid());
    uint64_t e0=0,e1=0,e2=0;
    CHECK(scaffold.target_admit(0,true,e0)&&e0==1);
    CHECK(scaffold.target_admit(1,false,e1)&&e1==1);
    CHECK(scaffold.target_admit(2,true,e2)&&e2==1);
    CHECK(scaffold.admitted()==3&&scaffold.finished()==1);
    CHECK(!scaffold.target_admit(0,true,e0));
    CHECK(!scaffold.target_finish(1,1)); // already finished immediate EOS
    CHECK(!scaffold.target_finish(2,2)); // stale/wrong epoch
    CHECK(scaffold.target_finish(2,1));
    CHECK(scaffold.target_admit(2,true,e2)&&e2==2);
    CHECK(!scaffold.target_finish(2,1)); // replaced request
    CHECK(scaffold.target_finish(2,2));
    CHECK(scaffold.target_finish(0,1));
    CHECK(scaffold.admitted()==4&&scaffold.finished()==4);
    for(int slot=0;slot<4;slot++){
        DFlash4SlotSnapshot state;
        CHECK(scaffold.inactive_draft_ledger().snapshot(slot,state)&&!state.active&&!state.pending&&state.epoch==0);
    }
    std::printf("PASS %d CPU ownership/geometry/rollback/fence-order assertions; no GPU or native batch DFlash claim\n",checks);
}
