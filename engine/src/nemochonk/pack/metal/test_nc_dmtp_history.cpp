#include "nc_dmtp_history.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>
#include <vector>

int main() {
    using namespace nchist;
    unsigned checks=0;
    const auto test=[&](bool yes){ ++checks; if(!yes){std::fprintf(stderr,"check %u FAIL\n",checks);std::abort();} };
    static_assert(recurrent_row_bytes==25165824 && convolution_row_bytes==6488064);
    static_assert(total_bytes(8)==253231104 && total_bytes(2)==63307776);
    static_assert((total_bytes(8)-total_bytes(2))*4==759693312);
    uint32_t rows=0;
    test(parse_rows(nullptr,rows)&&rows==8);
    test(parse_rows("8",rows)&&rows==8);
    test(parse_rows("2",rows)&&rows==2);
    for(const char* x:{"","0","1","3","4","7","9","02","2 "," 2","2garbage","-2"})
        test(!parse_rows(x,rows));
    test(state_geometry(32,recurrent_row_bytes,convolution_row_bytes));
    test(!state_geometry(31,recurrent_row_bytes,convolution_row_bytes));
    test(!state_geometry(33,recurrent_row_bytes,convolution_row_bytes));
    test(!state_geometry(32,recurrent_row_bytes-4,convolution_row_bytes));
    test(!state_geometry(32,recurrent_row_bytes,convolution_row_bytes+4));
    test(history_geometry(2,recurrent_bytes(2),convolution_bytes(2)));
    test(!history_geometry(2,recurrent_bytes(8),convolution_bytes(2)));
    test(!history_geometry(2,recurrent_bytes(2),convolution_bytes(2)-4));
    for (uint32_t k=0;k<=4;++k) for (uint32_t p=252;p<=258;++p)
        test(verify_legal(k,p,256)==(k==1&&p<=254));
    for(uint32_t k=0;k<=4;++k) for(uint32_t tc=0;tc<=3;++tc)
        for(uint32_t lm=250;lm<=258;++lm) for(uint32_t p=250;p<=258;++p)
            test(round_legal(tc,lm,p,k,256)==(k==1&&tc>=1&&tc<=2&&lm+tc==p&&p<=254));
    test(!round_legal(2,UINT32_MAX-1,0,1,UINT32_MAX));
    test(verify_legal(1,UINT32_MAX-2,UINT32_MAX));
    test(!verify_legal(1,UINT32_MAX-1,UINT32_MAX));
    test(!verify_legal(1,UINT32_MAX,UINT32_MAX));
    for(uint32_t t=0;t<5;++t)for(int lid=-1;lid<=32;++lid)
        test(history_write_legal(t,lid)==(t==2&&lid>=0&&lid<32));
    test(restore_legal(no_restore)); test(restore_legal(0));
    for(uint32_t r=1;r<8;++r)test(!restore_legal(r));
    // Enumerate exact shader address coverage with intervals, one per float4
    // recurrent lane pair and one per convolution thread; no real weights/GPU.
    for(uint32_t t=0;t<2;++t)for(uint32_t li=0;li<32;++li) {
        uint64_t rlo=uint64_t(t*32+li)*196608;
        uint64_t clo=uint64_t(t*32+li)*50688;
        // Local per-layer occupancy. Row-major mapping must cover every value
        // exactly once within its selected history row and GDP layer.
        std::array<unsigned char,196608> rseen{};
        std::array<unsigned char,50688> cseen{};
        for(uint32_t h=0;h<24;++h)for(uint32_t tid=0;tid<1024;++tid){
            uint32_t sg=tid/32,lane=tid%32,row0=sg*2;
            uint64_t a=((uint64_t(t)*32+li)*24*64+uint64_t(h)*64+row0)*128+4*lane;
            uint64_t b=a+128;
            for(unsigned j=0;j<4;++j) {
                test(a+j>=rlo&&a+j<rlo+rseen.size());
                test(b+j>=rlo&&b+j<rlo+rseen.size());
                test(rseen[a+j-rlo]++==0);test(rseen[b+j-rlo]++==0);
            }
            if(tid<704){
                uint32_t chan=tid<128?h*128+tid:tid<512?3072+h*384+tid-128:12288+h*192+tid-512;
                uint64_t c=(uint64_t(t)*32+li)*16896*3+chan*3;
                for(unsigned j=0;j<3;++j){test(c+j>=clo&&c+j<clo+cseen.size());test(cseen[c+j-clo]++==0);}
            }
        }
        test(std::all_of(rseen.begin(),rseen.end(),[](auto n){return n==1;}));
        test(std::all_of(cseen.begin(),cseen.end(),[](auto n){return n==1;}));
        test((rlo+rseen.size())*4<=recurrent_bytes(2));
        test((clo+cseen.size())*4<=convolution_bytes(2));
    }
    // Model accepted/rejected, early EOS/length, stop and reset of post-row
    // snapshots across multiple rounds. Only row0 or no_restore can be chosen.
    struct Sim {uint64_t before=0, after0=0, after1=0,current=0;};
    for(uint32_t m=0;m<=1;++m)for(uint32_t e=1;e<=m+1;++e){
        Sim s;uint64_t p=12,lm=11,tc=1;
        for(uint32_t round=0;round<50;++round){
            test(round_legal(tc,lm,p,1,256));
            s.before=s.current;s.after0=s.before*3+1;s.after1=s.after0*3+2;s.current=s.after1;
            const uint32_t restore=(e-1<1)?e-1:no_restore;
            test(restore_legal(restore));
            if(restore==0)s.current=s.after0;
            test(s.current==(e==1?s.after0:s.after1));
            lm=p;p+=e;tc=e;
        }
    }
    std::printf("DMTP compact history CPU ABI and transition checks %u PASS\n",checks);
}
