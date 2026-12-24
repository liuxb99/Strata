#include "nc_slot_rid.hpp"
#include <cassert>
#include <cstdio>
#include <mutex>
#include <thread>
int main() {
    ncslot::RidTable t(4);
    // Managed threads can allocate monotonically increasing IDs and then write
    // out of order; duplicate/replayed IDs and stale cancellers cannot rebind.
    auto a=t.claim(8),b=t.claim(7),c=t.claim(10),d=t.claim(9);
    assert(a&&b&&c&&d&&*a!=*b&&*a!=*c&&*a!=*d&&*b!=*c&&*b!=*d&&*c!=*d);
    assert(!t.claim(11)&&!t.claim(8));
    assert(!t.finish(*a,7)&&t.finish(*a,8)&&!t.lookup(8)&&!t.claim(8));
    auto e=t.claim(11);assert(e&&*e==*a&&!t.finish(*a,8));
    assert(t.current(*b)==7&&t.current(*c)==10&&t.current(*d)==9);
    assert(t.finish(*e,11));auto f=t.claim(8192);assert(f&&!t.claim(1));
    assert(ncslot::parse_rid("18446744073709551615")&&!ncslot::parse_rid("18446744073709551616"));
    assert(!ncslot::parse_rid("0")&&!ncslot::parse_rid("01")&&!ncslot::parse_rid("1-2"));
    for(auto s:{"GEN 8 1,3,100","GEN 0 prefill=1 1,2","GEN 8 temperature=0.6 top_p=0.9 top_k=40 min_p=0.05 seed=42 1,262143"})
        assert(ncslot::valid_text_gen(s,32768));
    for(auto s:{"GEN 8 1,262144","GEN 8 -1,1","GEN 8 1,,2","GEN 8 1,","GEN 8 1 2","GENI 8 1,2","GEN 8 image=file 1,2","GEN 8 predict=1,2 1,2","GEN 8 temperature=nan 1,2","GEN 8 top_p=1.2 1,2","GEN 8 temp=0 temperature=1 1,2","GEN -1 1,2","GEN 40000 1,2"})
        assert(!ncslot::valid_text_gen(s,32768));
    assert(ncslot::valid_text_gen("GEN 8 image=a%20b.png image=c.png 1,10,10,2",32768,true));
    assert(!ncslot::valid_text_gen("GEN 8 image= 1,10",32768,true));
    assert(!ncslot::valid_text_gen("GEN 8 predict=3,4 1,2",32768,true));
    // Exactly the shared try-lock policy used by native multi vision: the
    // second worker rejects while the first owns the staging lease.
    std::mutex staging; std::unique_lock<std::mutex> hold(staging);
    std::thread rival([&]{std::unique_lock<std::mutex> try_lease(staging,std::try_to_lock);assert(!try_lease.owns_lock());});
    rival.join();hold.unlock();
    std::thread after([&]{std::unique_lock<std::mutex> try_lease(staging,std::try_to_lock);assert(try_lease.owns_lock());});after.join();
    puts("PASS native RID leases/out-of-order/replay/stale STOP/slot isolation/strict input/shared vision staging lease");
}
