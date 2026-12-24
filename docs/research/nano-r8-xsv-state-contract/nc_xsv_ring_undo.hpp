// CPU-only reference. Native MSL is deliberately unchanged.
#pragma once
#include "nc_xsv_state_contract.hpp"
#include <cstring>
namespace xsvstate {
// Actual ring Q8 storage per position: separate K/V 256-byte rows and
// separate FP32 scale words. Tags exist only in the CPU oracle, not on GPU.
struct NativeRingRow {
    std::array<uint8_t,256> k{},v{};
    uint32_t ks=0,vs=0;
    bool operator==(const NativeRingRow&)const=default;
};
static_assert(sizeof(NativeRingRow)==520);
struct RingCell {
    uint32_t tag=UINT32_MAX;
    NativeRingRow data;
    bool operator==(const RingCell&)const=default;
};
struct Ring {
    uint32_t lo=0,end=0;
    std::vector<RingCell> cells;
    bool operator==(const Ring&)const=default;
    bool valid() const {
        const auto w=cells.size();
        return w>=4&&!(w&(w-1))&&lo<=end&&end-lo<=w;
    }
    bool append(uint32_t p,const NativeRingRow& row){
        if(!valid()||p!=end||end==UINT32_MAX)return false;
        uint32_t w=uint32_t(cells.size());
        cells[p&(w-1)]={p,row};++end;
        lo=std::max(lo,end>w?end-w:0u);return true;
    }
};
// Save all overwritten physical cells before first speculative write,
// including initially unused cells (preserves raw reference state as well).
// Fixed draft k<=3 => at most k-1=2 provisional appends.
class RingUndo {
    enum class State {Empty,Open,Restored,Poison,Invalid};
    State state_=State::Empty;
    Ring* ring_=nullptr;
    xsv::Lease lease_{};
    uint32_t base_=0,lo_=0,n_=0,wrote_=0;
    std::array<RingCell,2> undo_{};
    static bool same(xsv::Lease a,xsv::Lease b){return a.slot==b.slot&&a.rid==b.rid&&a.gen==b.gen;}
public:
    RingUndo()=default;
    RingUndo(const RingUndo&)=delete;RingUndo& operator=(const RingUndo&)=delete;
    bool begin(Ring& r,xsv::Lease l,uint32_t depth) {
        if(state_!=State::Empty||!r.valid()||!l.rid||!l.gen||l.slot>=4||depth<1||depth>3||r.end>UINT32_MAX-depth)return false;
        ring_=&r;lease_=l;base_=r.end;lo_=r.lo;n_=depth-1;
        for(uint32_t j=0;j<n_;j++)undo_[j]=r.cells[(base_+j)&(r.cells.size()-1)];
        state_=State::Open;return true;
    }
    bool provisional(xsv::Lease l,uint32_t p,const NativeRingRow& row){
        if(state_!=State::Open||!same(l,lease_)||wrote_>=n_||p!=base_+wrote_)return false;
        // Match native commit_ring=false physical overwrite, leave logical
        // committed lo/end unchanged. Draft attention uses its own eff_lo.
        ring_->cells[p&(ring_->cells.size()-1)]={p,row};++wrote_;return true;
    }
    Tx resolve(xsv::Lease l,ncslot::FenceStatus f,uint32_t actual_depth=0){
        if(state_==State::Poison)return Tx::Poison;
        if(state_!=State::Open||!same(l,lease_))return Tx::Invalidate;
        if(f==ncslot::FenceStatus::Unknown){state_=State::Poison;return Tx::Poison;}
        // Known error: reset whole slot; do not attempt replay or trust snapshots.
        if(actual_depth==0)actual_depth=n_+1; // fixed-depth caller default
        if(f!=ncslot::FenceStatus::Completed||actual_depth>n_+1||wrote_!=actual_depth-1||ring_->end!=base_||ring_->lo!=lo_){state_=State::Invalid;return Tx::Invalidate;}
        for(uint32_t j=0;j<wrote_;j++)ring_->cells[(base_+j)&(ring_->cells.size()-1)]=undo_[j];
        state_=State::Restored;
        return Tx::Complete;
    }
    bool catchup(xsv::Lease l,uint32_t p,const NativeRingRow& row) {
        return state_==State::Restored&&same(l,lease_)&&ring_->append(p,row);
    }
};
} // namespace xsvstate
