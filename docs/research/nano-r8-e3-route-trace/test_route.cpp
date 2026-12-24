#include "nc_r8_e3_route_trace.hpp"
#include <cassert>
#include <cstdio>
#include <limits>
using namespace r8e3;
Raw make(bool distinct){
    Raw r{};r.meta[0]=distinct?80:20;
    for(unsigned i=0;i<Pairs;i++){
        const unsigned e=distinct?i:i%10;unsigned g=distinct?i:i%10+10*(i/40);
        r.idx[i]=e;r.w[i]=.316f;r.groups[g].expert=e;
        auto& x=r.groups[g];x.q[x.count++]=i;
    }
    return r;
}
int main(){
    auto a=make(false),b=make(true);
    auto x=validate(a,36,37),y=validate(b,36,36);
    assert(x&&x->distinct==10&&x->groups==20&&x->counts[4]==20&&x->empty_tgs==21120&&x->logical_bytes==20ull*12288*(98+110));
    assert(y&&y->distinct==80&&y->groups==80&&y->counts[1]==80&&y->empty_tgs==0);
    auto bad=a;bad.meta[1]=1;assert(!validate(bad,36,37));
    bad=a;bad.meta[0]=0;assert(!validate(bad,36,37));
    bad=a;bad.meta[0]=81;assert(!validate(bad,36,37));
    bad=a;bad.idx[0]=512;assert(!validate(bad,36,37));
    bad=a;bad.idx[0]=bad.idx[1];assert(!validate(bad,36,37));
    bad=a;bad.groups[0].q[1]=bad.groups[0].q[0];assert(!validate(bad,36,37));
    bad=a;bad.groups[0].count=5;assert(!validate(bad,36,37));
    bad=a;bad.w[0]=std::numeric_limits<float>::quiet_NaN();assert(!validate(bad,36,37));
    bad=a;bad.w[1]=-1;assert(!validate(bad,36,37));
    bad=a;bad.w[0]=.1f;assert(!validate(bad,36,37));
    assert(!validate(a,0,37));
    printf("PASS E3 synthetic source-order spill, U20/80, route and malformed negative controls, trace_bytes=%zu\n",TraceBytes);
}
