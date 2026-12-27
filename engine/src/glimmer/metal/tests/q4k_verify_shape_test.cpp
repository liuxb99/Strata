#include "q4k_verify_shape.hpp"
#include <cassert>
#include <cstdio>
using glimmer_q4k_verify::eligible;
int main() {
    constexpr int K=512,N=73,RB=288,XS=516,YS=77;
    constexpr size_t WB=N*RB;
    for(int t=1;t<=18;++t) {
        const size_t xb=((t-1)*XS+K)*4u, yb=((t-1)*YS+N)*4u;
        const bool valid=t>=5&&t<=16;
        assert(eligible(12,t,K,N,RB,XS,YS,WB,xb,yb)==valid);
        if(valid) {
            assert(!eligible(12,t,K,N,RB,XS,YS,WB-1,xb,yb));
            assert(!eligible(12,t,K,N,RB,XS,YS,WB,xb-1,yb));
            assert(!eligible(12,t,K,N,RB,XS,YS,WB,xb,yb-1));
            assert(!eligible(13,t,K,N,RB,XS,YS,WB,xb,yb));
            assert(!eligible(12,t,K,N,RB+1,XS,YS,WB,xb,yb));
            assert(!eligible(12,t,K,N,RB,XS+1,YS,WB,xb,yb));
            assert(!eligible(12,t,K,N,RB,XS,N-1,WB,xb,yb));
            assert(!eligible(12,t,K-1,N,RB,XS,YS,WB,xb,yb));
        }
    }
    std::puts("q4k verify guard: 114 positive/negative assertions PASS");
}
