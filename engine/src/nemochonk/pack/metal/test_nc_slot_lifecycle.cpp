#include "nc_slot_lifecycle.hpp"
#include <atomic>
#include <cassert>
#include <thread>
#include <iostream>
int main() {
    using namespace ncslot;
    uint64_t bytes = 0;
    assert(page_bytes(1, 16384, bytes) && bytes == 16384);
    assert(!page_bytes(UINT64_MAX, 16384, bytes));
    assert(!page_bytes(123, 3, bytes));
    Admission a{40*GIB, 4*GIB, GIB, 65*GIB, 110*GIB, 8*GIB, 4};
    assert(admitted_total(a) == 61*GIB);
    a.operator_cap_bytes = 60*GIB; assert(!admitted_total(a));
    a.operator_cap_bytes = 65*GIB; a.recommended_bytes = 60*GIB; assert(!admitted_total(a));
    a.recommended_bytes = 110*GIB; a.total_slots = 5; assert(!admitted_total(a));
    a.total_slots = 4; a.additional_slot_bytes = UINT64_MAX; assert(!admitted_total(a));
    RequestState sa, sb;
    sa.cached = {1,2,3}; sb.cached = {7,8}; sa.drafter = {true,2,1,3};
    sb.invalidate(); assert(sa.cached.size() == 3 && sa.drafter.valid && sb.cached.empty() && !sb.drafter.valid);
    Lifecycle first, second;
    std::atomic<unsigned> wins{0}; std::vector<std::thread> ts;
    for (int i=0; i<24; ++i) ts.emplace_back([&]{ if (first.acquire()) ++wins; });
    for (auto& t : ts) t.join();
    assert(wins==1 && !first.available() && first.active(1) && !first.active(2));
    auto s = second.acquire(); assert(s && !second.available());
    assert(!first.finish(2,true)); assert(first.finish(1,true));
    auto s2 = first.acquire(); assert(s2 && *s2==2);
    assert(!first.finish(1,true)); assert(!first.finish(*s2,false)); assert(!first.finish(*s2,true));
    assert(!first.available() && !first.acquire() && !first.active(*s2));
    assert(second.finish(*s,true) && second.available());
    std::cout << "PASS slot admission overflow/cap, independent request state, race-free leases, stale fence rejection, unknown GPU completion sticky\n";
}
