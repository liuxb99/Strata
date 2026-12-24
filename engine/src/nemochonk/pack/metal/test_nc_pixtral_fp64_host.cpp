#include "nc_pixtral_fp64_oracle.hpp"
#include <cassert>
using namespace ncvisoracle;
int main(){
    for(unsigned n:direct_n){auto x=logits(n);std::vector<float> cpu;std::vector<double> ref;assert(cpu_original(x,MAX_M,n,cpu)&&softmax64<float>(x,MAX_M,n,ref));
        auto e=compare(cpu,ref);print("CPU_ORIGINAL_DIRECT",n,MAX_M,e);assert(prob_gate(e,sumerr(cpu,MAX_M,n)));
        double sum=0;for(unsigned i=0;i<n;++i)sum+=ref[i];assert(std::abs(sum-1)<1e-12);
        auto wrong=cpu;wrong[0]+=0.01f;assert(!prob_gate(compare(wrong,ref),sumerr(wrong,MAX_M,n)));
        wrong=cpu;wrong[0]=std::numeric_limits<float>::quiet_NaN();assert(compare(wrong,ref).nonfinite>0);
        x[0]=std::numeric_limits<float>::infinity();assert(!cpu_original(x,MAX_M,n,cpu)&&!softmax64<float>(x,MAX_M,n,ref));
    }
    for(unsigned n:chain_n){constexpr unsigned rows=3;auto q=matrix(rows,HEAD_DIM,1),k=matrix(n,HEAD_DIM,9),v=matrix(n,HEAD_DIM,23);
        auto s=qk64(q,k,rows,n);assert(s.size()==size_t(rows)*n);std::vector<double> p;assert(softmax64<double>(s,rows,n,p));auto gold=pv64(p,v,rows,n);assert(gold.size()==rows*HEAD_DIM&&finite<double>(gold));
        std::vector<float> sf(s.begin(),s.end()),pc;assert(cpu_original(sf,rows,n,pc));std::vector<double> pc64(pc.begin(),pc.end());auto z=pv64(pc64,v,rows,n);std::vector<float> output(z.begin(),z.end());auto metric=compare(output,gold);print("HOST_ROUNDED_QK_CPU_SOFTMAX_FP64_PV",n,rows,metric);assert(pv_gate(metric));
        assert(qk64({},k,rows,n).empty()&&pv64({},v,rows,n).empty());
    }
    // Independent FP64 attention analytic control: zero query gives uniform P.
    std::vector<float> q(HEAD_DIM,0.0f),k(31*HEAD_DIM,1.0f),v(31*HEAD_DIM,0.25f);auto s=qk64(q,k,1,31);std::vector<double> p;assert(softmax64<double>(s,1,31,p));auto z=pv64(p,v,1,31);for(double x:z)assert(std::abs(x-0.25)<1e-14);
    auto ref=std::vector<double>{0.25,-0.25,0.0};auto near=std::vector<float>{0.25f,std::nextafter(-0.25f,-1.0f),-0.0f};auto met=compare(near,ref);assert(met.ulp_hist[0]==2&&met.ulp_hist[1]==1&&met.max_ulp==1);assert(compare(std::span<const float>{},ref).nonfinite);
    puts("PASS host FP64 reference, original CPU comparisons, known uniform attention, ULP and injected-error controls; Metal NOT_VERIFIED");
}
