#include <assert.h>
#include <stdio.h>
#include "fbr_window.h"
int main(void) {
    uint64_t pages[] = {4096, 16384};
    for (unsigned j=0;j<2;j++) {
        uint64_t p=pages[j], G=1ULL<<30;
        assert(!fbr_window_bytes(40*G,p-1,p));
        assert(!fbr_window_bytes(0,p,p));
        assert(!fbr_window_bytes(40*G,8*G,0));
        assert(fbr_window_bytes(40*G,8*G,p)==G);
        assert(fbr_window_bytes(40*G,p+1,p)==p);
        assert(fbr_window_charge(1,p)==p);
        assert(fbr_window_bytes(1,p,p)==1);
        uint64_t left=8*G, file=40598237632ULL, requested=0;
        while(file && left>=p) {
            uint64_t n=fbr_window_bytes(file,left,p), c=fbr_window_charge(n,p);
            assert(n && c <= left && c<=G);
            file-=n; left-=c; requested+=c;
        }
        assert(requested==8*G && file>0);
        for(uint64_t b=0;b<5*p;b+=127) {
            for(uint64_t f=1;f<5*p;f+=129) {
                uint64_t n=fbr_window_bytes(f,b,p);
                assert(n<=f);
                if(n) assert(fbr_window_charge(n,p)<=b);
            }
        }
    }
    puts("window budget arithmetic PASS (4KiB/16KiB, partial EOF, sub-page, 40GB/8GiB repro)");
}
