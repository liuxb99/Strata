#include "nc_slot_rid.hpp"
#include <cassert>
#include <cstdio>
int main(){ncslot::RidTable r(4);
 for(unsigned n=1;n<=4;n++)assert(r.claim(n));
 assert(r.reserve(5,2)&&r.reserve(6,2)&&!r.reserve(7,2)&&!r.reserve(5,2));
 assert(!r.claim(5)&&!r.lookup(5)&&r.pending(5)&&!r.claim_reserved(5));
 assert(r.cancel_reserved(6)&&!r.reserve(6,2)&&!r.cancel_reserved(6)&&r.stale_or_owned(6)&&!r.stale_or_owned(99));
 assert(r.finish(0,1)&&r.claim_reserved(5)&&r.lookup(5)&&!r.pending(5)&&!r.cancel_reserved(5));
 assert(r.finish(0,5)&&r.reserve(8,2)&&r.claim(5000)&&r.pending(8)); // advance seen window
 assert(r.finish(0,5000)&&r.claim_reserved(8)&&r.finish(0,8)&&!r.claim(8)); // old pending survives watermark
 assert(r.pending_count()==0&&r.stale_or_owned(8)&&r.stale_or_owned(5000));
 puts("PASS production RidTable staged admission: capacity/full slots/duplicates/cancel/handoff/watermark");
}
