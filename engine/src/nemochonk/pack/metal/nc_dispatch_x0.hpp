// Host arithmetic for standalone (no model) dispatch-chain timing.
#pragma once
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
namespace ncslot {
struct DispatchX0Point {double count,gpu_us;};
struct DispatchX0Fit {double intercept_us,slope_us,r2;};
inline std::optional<DispatchX0Fit> fit_dispatch_x0(std::span<const DispatchX0Point> x) {
    if(x.size()<3)return std::nullopt;
    double a=0,b=0;
    for(const auto& p:x){
        if(!std::isfinite(p.count)||p.count<=0||!std::isfinite(p.gpu_us)||p.gpu_us<=0)return std::nullopt;
        a+=p.count;b+=p.gpu_us;
    }
    a/=x.size();b/=x.size();
    double xx=0,xy=0,yy=0;
    for(const auto& p:x){double dx=p.count-a,dy=p.gpu_us-b;xx+=dx*dx;xy+=dx*dy;yy+=dy*dy;}
    if(!(xx>0)||!(yy>0))return std::nullopt;
    double slope=xy/xx,intercept=b-slope*a,r2=xy*xy/(xx*yy);
    if(!std::isfinite(slope)||slope<=0||!std::isfinite(intercept)||!std::isfinite(r2))return std::nullopt;
    return DispatchX0Fit{intercept,slope,r2};
}
inline bool valid_gpu_span(double begin,double end){return std::isfinite(begin)&&std::isfinite(end)&&begin>0&&end>begin;}
}
