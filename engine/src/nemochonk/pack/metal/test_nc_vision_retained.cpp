// CPU-only retained-row budget, no runtime/GPU/model dependencies.
#include "nc_vision_retained.hpp"
#include <cassert>
#include <thread>
#include <vector>
#include <cstdio>
int main(){
    ncslot::VisionRetained p;
    {ncslot::VisionRowsLease a(&p),b(&p),c(&p);
     assert(a.hold(30,100)&&b.hold(60,100)&&p.remaining(100)==10);
     assert(!c.hold(11,100)&&!a.hold(1,100));
     a.release();a.release();assert(p.used()==60);
     assert(c.hold(40,100)&&p.used()==100);
    }
    assert(p.used()==0);
    std::vector<std::thread> threads;
    for(int i=0;i<4;++i)threads.emplace_back([&]{
      for(int j=0;j<10000;++j){ncslot::VisionRowsLease l(&p);assert(l.hold(25,100));assert(p.used()<=100);}
    });
    for(auto& t:threads)t.join();
    assert(p.used()==0);
    ncslot::VisionRowsLease overflow(&p);
    assert(!overflow.hold(UINT64_MAX,100));
    puts("PASS bounded aggregate retained rows, rejection, idempotent release, RAII, four concurrent slots");
}
