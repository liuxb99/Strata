// CPU-only fixtures. Values are synthetic, never reported as measured GPU cost.
#include "nc_dispatch_x0.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>
using namespace ncslot;
int main(){
    const std::array<DispatchX0Point,4> ideal={{{1,7},{16,37},{64,133},{425,855}}};
    auto f=fit_dispatch_x0(ideal);assert(f&&std::abs(f->intercept_us-5)<1e-10&&std::abs(f->slope_us-2)<1e-10&&std::abs(f->r2-1)<1e-10);
    auto p=ideal;p[0].gpu_us=0;assert(!fit_dispatch_x0(p));
    p=ideal;p[0].gpu_us=std::numeric_limits<double>::infinity();assert(!fit_dispatch_x0(p));
    p=ideal;for(auto& y:p)y.count=4;assert(!fit_dispatch_x0(p));
    p=ideal;for(auto& y:p)y.gpu_us=4;assert(!fit_dispatch_x0(p));
    p=ideal;for(auto& y:p)y.gpu_us=1000-y.count;assert(!fit_dispatch_x0(p));
    assert(!fit_dispatch_x0(std::span(ideal).first(2)));
    assert(valid_gpu_span(100.0,100.001)&&!valid_gpu_span(0,0)&&!valid_gpu_span(3,2));
    puts("PASS X0 CPU arithmetic only: fit intercept/slope/r2, degenerate and invalid timestamp rejection");
}
