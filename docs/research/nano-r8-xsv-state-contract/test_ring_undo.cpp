#include "nc_xsv_ring_undo.hpp"
#include <cassert>
#include <cstdio>
using namespace xsvstate;
using U=uint32_t;
NativeRingRow row(U position,U identity){
    NativeRingRow r;for(U i=0;i<256;i++){r.k[i]=uint8_t(position*3+i*11+identity);r.v[i]=uint8_t(position*7+i*5+identity);}
    r.ks=position*2654435761u+identity;r.vs=~r.ks;return r;
}
bool causal(const Ring&r){for(U p=r.lo;p<r.end;p++)if(r.cells[p&(r.cells.size()-1)].tag!=p)return false;return true;}
int main(){
    using F=ncslot::FenceStatus;
    unsigned cases=0; xsv::Lease l{0,13,5};
    for(U w:{8u,16384u})for(U start:{w-2,w-1,w,w+1,2*w-1,2*w})for(U depth=1;depth<=3;depth++)for(U emitted=1;emitted<=depth+1;emitted++){
        Ring r;r.cells.resize(w);
        for(U p=0;p<start;p++)assert(r.append(p,row(p,9)));
        Ring expected=r,other=r;
        RingUndo tx;assert(tx.begin(r,l,depth));
        assert(!tx.begin(other,l,depth));
        xsv::Lease stale=l;stale.gen++;
        for(U j=0;j<depth-1;j++){
            assert(!tx.provisional(stale,start+j,row(start+j,99)));
            assert(tx.provisional(l,start+j,row(start+j,42)));
        }
        assert(tx.resolve(stale,F::Completed)==Tx::Invalidate);
        assert(tx.resolve(l,F::Completed)==Tx::Complete&&r==expected&&causal(r));
        // Catch-up commits the rows actually emitted; payload distinct from
        // speculative row to detect mistaken reuse. Include EOS/length e=1.
        for(U j=0;j<emitted;j++){
            auto actual=row(start+j,8);
            assert(tx.catchup(l,start+j,actual)&&expected.append(start+j,actual));
        }
        assert(r==expected&&causal(r)&&other.end==start);
        assert(!tx.catchup(stale,r.end,row(r.end,0)));
        assert(tx.resolve(l,F::Completed)==Tx::Invalidate);
        ++cases;
    }
    Ring r;r.cells.resize(8);for(U p=0;p<8;p++)assert(r.append(p,row(p,1)));
    auto expected=r;
    {RingUndo tx;assert(tx.begin(r,l,3));assert(tx.provisional(l,8,row(8,0)));
     assert(tx.resolve(l,F::Completed)==Tx::Invalidate);assert(!tx.catchup(l,8,row(8,0)));}
    r=expected;
    {RingUndo tx;assert(tx.begin(r,l,3));assert(tx.provisional(l,8,row(8,0)));assert(tx.provisional(l,9,row(9,0)));
     auto raw=r;assert(tx.resolve(l,F::Unknown)==Tx::Poison&&r==raw);assert(tx.resolve(l,F::Completed)==Tx::Poison&&!tx.catchup(l,8,row(8,0)));}
    for(U actual:{1u,2u}){r=expected;RingUndo tx;assert(tx.begin(r,l,3));
      for(U j=0;j<actual-1;j++)assert(tx.provisional(l,8+j,row(8+j,0)));
      assert(tx.resolve(l,F::Completed,actual)==Tx::Complete&&r==expected);}
    r=expected;
    {RingUndo tx;assert(tx.begin(r,l,2));assert(tx.provisional(l,8,row(8,0)));
     assert(tx.resolve(l,F::ErrorFenced)==Tx::Invalidate&&!tx.catchup(l,8,row(8,0)));}
    printf("PASS %u ring undo cases W=8/16384, depth1..3, emitted1..k+1, before/wrap/after, byte exact K/V/scales+tags, adaptive depth1/2, stale/partial/error/unknown rejects. Payload bound=1040 bytes/slot or 4160/four (excluding CPU oracle tags/metadata).\n",cases);
}
