#include "nc_xsv_layout_contract.hpp"
#include <cassert>
#include <cstdio>
using U=uint32_t;using namespace xsvstate;
int main(){
    unsigned layouts=0;for(U R=1;R<=8;R++)for(U row0=0;row0<R;row0++)for(U n=1;n<=std::min(4u,R-row0);n++){
      auto o=offsets(R,row0,n);assert(o);
      assert(o->proj+uint64_t(n)*18528*4<=uint64_t(R)*18528*4);
      assert(o->q+uint64_t(n)*4096*4<=uint64_t(R)*4096*4);
      assert(o->k>=uint64_t(R)*4096*4&&o->k+uint64_t(n)*256*4<=uint64_t(R)*(4096+256)*4);
      assert(o->v>=uint64_t(R)*(4096+256)*4&&o->v+uint64_t(n)*256*4<=uint64_t(R)*(4096+512)*4);
      assert(o->ik>=uint64_t(R)*(4096+512)*4&&o->ik+uint64_t(n)*128*4<=uint64_t(R)*4736*4);
      assert(o->qi+uint64_t(n)*512*4<=uint64_t(R)*512*4&&o->wi>=uint64_t(R)*512*4&&o->wi+uint64_t(n)*4*4<=uint64_t(R)*516*4);
      if(row0+n<R){auto next=offsets(R,row0+n,1);assert(next&&next->q==o->q+uint64_t(n)*4096*4&&next->k==o->k+uint64_t(n)*256*4&&next->wi==o->wi+uint64_t(n)*4*4);}
      ++layouts;
    }
    assert(!offsets(8,7,2)&&!offsets(9,0,1)&&!offsets(8,0,5)&&!offsets(8,9,1));
    auto mt0=mtp_plan(126,2,0,16384,262144),mt1=mtp_plan(127,2,0,16384,262144),mt2=mtp_plan(16383,2,0,16384,262144),mt3=mtp_plan(262143,2,0,16384,262144);
    assert(mt0&&mt0->len==128&&mt0->split==1&&mt1&&mt1->len==129&&mt1->split==3&&mt2&&mt2->lo==1&&mt2->len==16384&&mt2->split==32&&!mt3);
    printf("PASS %u byte offset segments (Q/K/V/ik, QI/WI, GDP) + actual MTP 128/129 split threshold/wrap/context bounds\n",layouts);

}
