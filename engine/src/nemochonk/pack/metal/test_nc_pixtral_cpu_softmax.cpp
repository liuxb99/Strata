#include "nc_pixtral_cpu_softmax.hpp"
#include <cassert>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>
using namespace strata::nemochonk;
using Clock=std::chrono::steady_clock;
// Independent literal of the production default loop.
static bool baseline(float* sc,uint32_t m,uint32_t N) {
    for(uint32_t r=0;r<m;++r) {
        auto* row=sc+size_t(r)*N;
        float mx=-INFINITY;for(uint32_t c=0;c<N;++c){if(!std::isfinite(row[c]))return false;mx=std::max(mx,row[c]);}
        double total=0;for(uint32_t c=0;c<N;++c){row[c]=std::exp(row[c]-mx);total+=row[c];}
        if(!(total>0)||!std::isfinite(total))return false;
        for(uint32_t c=0;c<N;++c)row[c]/=float(total);
    }
    return true;
}
static std::vector<float> input(uint32_t m,uint32_t n) {
    std::mt19937 rng(43);std::uniform_real_distribution<float> random(-32,32);
    std::vector<float> a(size_t(m)*n);
    for(uint32_t r=0;r<m;++r)for(uint32_t i=0;i<n;++i) {
        float x=random(rng);
        if(r%8==0)x+=1000;if(r%8==1)x-=1000;
        if(r%8==2)x=0;if(r%8==3)x=i?-1000.0f:1000.0f;
        if(r%8==4)x=float(i%17)*0.000001f;
        if(r%8==5)x=i%2?0.0f:-0.0f;
        a[size_t(r)*n+i]=x;
    }
    return a;
}
int main(){
    unsigned threads=0;
    assert(nc_cpu_softmax_threads(nullptr,threads)&&threads==1);
    assert(nc_cpu_softmax_threads("1",threads)&&threads==1);
    assert(nc_cpu_softmax_threads("2",threads)&&threads==2);
    assert(nc_cpu_softmax_threads("4",threads)&&threads==4);
    for(auto s:{"","0","3","8","-1","4x"})assert(!nc_cpu_softmax_threads(s,threads));
    assert(nc_cpu_softmax_tile(nullptr,1,2,1)==NcCpuSoftmaxError::BadShape);
    float x=1;
    assert(nc_cpu_softmax_tile(&x,0,2,1)==NcCpuSoftmaxError::BadShape);
    assert(nc_cpu_softmax_tile(&x,129,2,1)==NcCpuSoftmaxError::BadShape);
    assert(nc_cpu_softmax_tile(&x,1,0,1)==NcCpuSoftmaxError::BadShape);
    assert(nc_cpu_softmax_tile(&x,1,12101,1)==NcCpuSoftmaxError::BadShape);
    assert(nc_cpu_softmax_tile(&x,1,1,8)==NcCpuSoftmaxError::BadShape);
    size_t scalars=0, cases=0;
    for(uint32_t m:{1u,2u,3u,7u,31u,127u,128u})for(uint32_t n:{1u,31u,128u,257u,1024u,1972u,2000u,5624u,12100u}){
        auto a=input(m,n),ref=a;assert(baseline(ref.data(),m,n));
        for(unsigned w:{1u,2u,4u}){
            auto candidate=a;
            assert(nc_cpu_softmax_tile(candidate.data(),m,n,w)==NcCpuSoftmaxError::None);
            assert(!std::memcmp(candidate.data(),ref.data(),ref.size()*sizeof(float)));
            scalars+=ref.size();++cases;
        }
        for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
            auto test=a;test[size_t(m-1)*n+n-1]=bad;
            assert(nc_cpu_softmax_tile(test.data(),m,n,4)==NcCpuSoftmaxError::Nonfinite);
        }
    }
    printf("PASS CPU bitwise cases=%zu scalar_comparisons=%zu, invalid env/shape/nonfinite controls\n",cases,scalars);
    for(uint32_t n:{1024u,2000u,5624u}){
        constexpr uint32_t m=128;auto a=input(m,n),ref=a;assert(baseline(ref.data(),m,n));
        for(unsigned w:{1u,2u,4u}){
            // Low load sample only, no production performance claim.
            constexpr int reps=12;double ms=0;
            for(int i=0;i<reps;++i){
                auto z=a;
                const auto t=Clock::now();
                if(w==1)assert(baseline(z.data(),m,n));else assert(nc_cpu_softmax_tile(z.data(),m,n,w)==NcCpuSoftmaxError::None);
                ms+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
                assert(!std::memcmp(z.data(),ref.data(),ref.size()*sizeof(float)));
            }
            printf("CPU microbench N=%u rows=%u threads=%u repetitions=%d mean_ms=%.6f\n",n,m,w,reps,ms/reps);
        }
    }
}
