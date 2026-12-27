#pragma once
// CPU-only planning/ownership contract for the exact Muse DFlash-2 geometry.
// This header is not wired to Metal, does not schedule dispatch, and does not
// attest a caller-provided GPU fence serial. Batch DFlash remains unsupported
// until actual GPU per-slot state/verification/rollback and parity are proven.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::glimmer {
struct DFlash4RingGeometry {
    static constexpr int max_slots=4, layers=5, window=2048, physical_width=16;
    static constexpr int kv_heads=8, head_dim=128, elem_bytes=2;
    static constexpr size_t token_bytes=kv_heads*head_dim*elem_bytes;
    static constexpr int max_model_context=1048576;
    int slots=0, cap=0, max_context=0;
    bool valid() const noexcept {
        return slots>=1&&slots<=max_slots&&cap>=window+physical_width&&cap<=max_model_context&&
               max_context>=physical_width&&max_context<=max_model_context;
    }
    // A layer/K or layer/V allocation has [slot][ring token][head][dim].
    // K/V and layers are distinct allocations, not part of this byte offset.
    bool layer_side_bytes(size_t& bytes) const noexcept {
        bytes=0;if(!valid())return false;
        if(size_t(cap)>std::numeric_limits<size_t>::max()/token_bytes/size_t(slots))return false;
        bytes=size_t(slots)*size_t(cap)*token_bytes;return true;
    }
    bool slot_byte_range(int slot,size_t& begin,size_t& end) const noexcept {
        begin=end=0;size_t total=0;
        if(!layer_side_bytes(total)||slot<0||slot>=slots)return false;
        size_t stride=size_t(cap)*token_bytes;
        begin=size_t(slot)*stride;end=begin+stride;
        return end<=total;
    }
    bool token_byte_offset(int slot,int64_t position,size_t& offset) const noexcept {
        offset=0;size_t begin=0,end=0;
        if(position<0||position>=max_context||!slot_byte_range(slot,begin,end))return false;
        offset=begin+size_t(position%cap)*token_bytes;
        return offset<=end-token_bytes;
    }
};

struct DFlash4Reservation {
    int slot=-1;
    uint64_t epoch=0, id=0;
    int64_t begin=0, physical_end=0;
    int verify_width=0;
};

struct DFlash4SlotSnapshot {
    bool active=false, pending=false, draining=false;
    uint64_t epoch=0, last_fence_serial=0, last_reservation_id=0;
    int64_t committed_end=0, physical_oldest=0, valid_from=0;
    DFlash4Reservation reservation{};
};

// Per-slot committed tap ownership, independent from target KV/suffix/RNG.
// Caller must only report fence/ingested rows after actual GPU completion;
// this CPU model verifies ordering and ownership, not GPU execution.
class DFlash4SlotLedger {
public:
    explicit DFlash4SlotLedger(DFlash4RingGeometry geometry) noexcept : g_(geometry) {}
    const DFlash4RingGeometry& geometry() const noexcept { return g_; }
    bool snapshot(int slot,DFlash4SlotSnapshot& out) const noexcept {
        out={};if(!good_slot(slot))return false;out=s_[size_t(slot)];return true;
    }
    // First admission only after a real contiguous tapped prefill covering
    // the last DFlash window. No prefix reuse of a different epoch.
    bool admit(int slot,uint64_t epoch,int64_t end,int64_t tapped_begin,int64_t tapped_end,
               uint64_t prefill_fence_serial) noexcept {
        if(!good_slot(slot))return false;
        auto& st=s_[size_t(slot)];
        if(st.active||st.pending||st.draining||!epoch||epoch<=st.epoch||
           prefill_fence_serial<=st.last_fence_serial||end<1||end>g_.max_context||
           tapped_begin<0||tapped_begin>need_begin(end)||tapped_end!=end)return false;
        DFlash4SlotSnapshot next{};
        next.active=true;next.epoch=epoch;next.last_fence_serial=prefill_fence_serial;
        next.committed_end=end;next.physical_oldest=std::max<int64_t>(0,end-g_.cap);
        next.valid_from=std::max(tapped_begin,next.physical_oldest);
        if(next.valid_from>need_begin(end))return false;
        st=next;return true;
    }
    // Reserve full 16 physical proposal writes even when target Verify only
    // checks W=K+1 (K=4/7/8/15). Near context boundary fallback target-only
    // rather than writing speculative positions past the exact configured cap.
    bool reserve(int slot,uint64_t epoch,int64_t expected_end,int width,
                 DFlash4Reservation& out) noexcept {
        out={};if(!good_slot(slot)||!verify_width(width))return false;
        auto& st=s_[size_t(slot)];
        if(!st.active||st.pending||st.draining||st.epoch!=epoch||
           st.committed_end!=expected_end||expected_end<0||
           expected_end>g_.max_context-DFlash4RingGeometry::physical_width||
           next_reservation_==std::numeric_limits<uint64_t>::max())return false;
        int64_t physical_end=expected_end+DFlash4RingGeometry::physical_width;
        int64_t oldest=std::max(st.physical_oldest,physical_end-g_.cap);
        // Ring slack must retain the entire last committed window even on
        // zero acceptance, independently for each slot.
        if(std::max(oldest,st.valid_from)>need_begin(expected_end))return false;
        DFlash4Reservation next{slot,epoch,++next_reservation_,expected_end,physical_end,width};
        st.last_reservation_id=next.id;st.pending=true;st.reservation=next;
        st.physical_oldest=std::max<int64_t>(0,oldest);
        out=next;return true;
    }
    // Number of committed input rows equals retained emitted outputs (old
    // anchor consumed and one successor emitted for each row). Early EOS,
    // STOP or length can retain fewer than accepted+anchor. Authoritative
    // actual native tap ingest/fence and output commit must precede this.
    bool commit_after_taps(const DFlash4Reservation& p,int accepted_draft,
                           int retained_outputs,int completed_tap_rows,uint64_t fence_serial) noexcept {
        if(!match(p))return false;
        auto& st=s_[size_t(p.slot)];
        if(st.draining||accepted_draft<0||accepted_draft>=p.verify_width||
           retained_outputs<1||retained_outputs>accepted_draft+1||
           completed_tap_rows!=retained_outputs||fence_serial<=st.last_fence_serial)return false;
        int64_t end=p.begin+retained_outputs;
        if(end>g_.max_context||std::max(st.physical_oldest,st.valid_from)>need_begin(end))return false;
        st.committed_end=end;st.valid_from=std::max(st.valid_from,st.physical_oldest);
        st.last_fence_serial=fence_serial;st.pending=false;st.reservation={};return true;
    }
    // No output was committed; only future physical scratch may have been
    // overwritten. Fence still required before these buffers can be reused.
    bool abort_after_fence(const DFlash4Reservation& p,uint64_t fence_serial) noexcept {
        if(!match(p))return false;
        auto& st=s_[size_t(p.slot)];
        if(st.draining||fence_serial<=st.last_fence_serial)return false;
        st.last_fence_serial=fence_serial;st.pending=false;st.reservation={};
        st.valid_from=std::max(st.valid_from,st.physical_oldest);return true;
    }
    // Prefix rollback only when all needed committed tap rows remain valid.
    // Target KV may still be reusable even when this returns false; rebuild
    // the draft tap window / target-only fallback, never use stale rows.
    bool rewind_committed(int slot,uint64_t epoch,int64_t end) noexcept {
        if(!good_slot(slot))return false;
        auto& st=s_[size_t(slot)];
        if(!st.active||st.pending||st.draining||st.epoch!=epoch||end<1||
           end>st.committed_end||need_begin(end)<std::max(st.physical_oldest,st.valid_from))return false;
        st.committed_end=end;return true;
    }
    // STOP/cancel while a proposal is in flight reserves its slot until
    // actual caller-observed completion. No reuse or new commit in drain.
    bool cancel(int slot,uint64_t epoch) noexcept {
        if(!good_slot(slot))return false;
        auto& st=s_[size_t(slot)];
        if(!st.active||st.epoch!=epoch)return false;
        if(st.pending){st.draining=true;return true;}
        clear_active(st);return true;
    }
    bool finish_cancel_after_fence(const DFlash4Reservation& p,uint64_t fence_serial) noexcept {
        if(!match(p))return false;
        auto& st=s_[size_t(p.slot)];
        if(!st.draining||fence_serial<=st.last_fence_serial)return false;
        st.last_fence_serial=fence_serial;clear_active(st);return true;
    }
    bool committed_range(int slot,uint64_t epoch,int64_t& begin,int64_t& end) const noexcept {
        begin=end=0;if(!good_slot(slot))return false;
        const auto& st=s_[size_t(slot)];
        if(!st.active||st.draining||st.epoch!=epoch)return false;
        begin=need_begin(st.committed_end);end=st.committed_end;
        return begin>=std::max(st.physical_oldest,st.valid_from);
    }
private:
    // A ledger-wide unique reservation prevents identical slot-local epoch/position/width from accepting a cross-slot retag.
    uint64_t next_reservation_=0;
    DFlash4RingGeometry g_;
    std::array<DFlash4SlotSnapshot,DFlash4RingGeometry::max_slots> s_{};
    bool good_slot(int slot) const noexcept { return g_.valid()&&slot>=0&&slot<g_.slots; }
    static int64_t need_begin(int64_t end) noexcept { return std::max<int64_t>(0,end-DFlash4RingGeometry::window); }
    static bool verify_width(int w) noexcept { return w==5||w==8||w==9||w==16; }
    bool match(const DFlash4Reservation& p) const noexcept {
        if(!good_slot(p.slot))return false;
        const auto& st=s_[size_t(p.slot)];const auto& q=st.reservation;
        return st.active&&st.pending&&st.epoch==p.epoch&&q.slot==p.slot&&q.epoch==p.epoch&&
               q.id==p.id&&q.begin==p.begin&&q.physical_end==p.physical_end&&q.verify_width==p.verify_width;
    }
    static void clear_active(DFlash4SlotSnapshot& st) noexcept {
        uint64_t epoch=st.epoch,fence=st.last_fence_serial;
        st={};st.epoch=epoch;st.last_fence_serial=fence;
    }
};
// Research allocation is explicit; missing env or literal 0 means stock.
// Never treat any other spelling, including empty, as permission.
inline bool parse_dflash_slot_scaffold_flag(const char* value,bool& enabled) noexcept {
    enabled=false;
    if(!value)return true;
    if(value[0]=='0'&&value[1]=='\0')return true;
    if(value[0]=='1'&&value[1]=='\0'){enabled=true;return true;}
    return false;
}

struct DFlash4TargetEpoch {
    uint64_t epoch=0;
    bool target_active=false;
};

// Native allocation scaffold bookkeeping only. BGEN is still target-only:
// admission records a target request epoch, NOT a draft-ledger admission or
// verified taps. No API here activates the draft ledger. Future integration
// needs actual GPU fences and tap coverage before draft state can be used.
class DFlash4SlotScaffold {
public:
    explicit DFlash4SlotScaffold(DFlash4RingGeometry g) noexcept : draft_(g) {}
    DFlash4SlotScaffold(const DFlash4SlotScaffold&)=delete;
    DFlash4SlotScaffold& operator=(const DFlash4SlotScaffold&)=delete;
    const DFlash4RingGeometry& geometry() const noexcept {return draft_.geometry();}
    const DFlash4SlotLedger& inactive_draft_ledger() const noexcept {return draft_;}
    bool valid() const noexcept {return geometry().valid()&&geometry().slots>=2;}
    uint64_t admitted() const noexcept {return admitted_;}
    uint64_t finished() const noexcept {return finished_;}
    bool target_snapshot(int slot,DFlash4TargetEpoch& out) const noexcept {
        out={};if(!good(slot))return false;out=target_[size_t(slot)];return true;
    }
    bool target_admit(int slot,bool ongoing,uint64_t& epoch) noexcept {
        epoch=0;if(!good(slot))return false;
        auto& r=target_[size_t(slot)];
        if(r.target_active||r.epoch==std::numeric_limits<uint64_t>::max()||
           admitted_==std::numeric_limits<uint64_t>::max()||
           (!ongoing&&finished_==std::numeric_limits<uint64_t>::max()))return false;
        ++r.epoch;++admitted_;r.target_active=ongoing;
        if(!ongoing)++finished_;
        epoch=r.epoch;return true;
    }
    bool target_finish(int slot,uint64_t epoch) noexcept {
        if(!good(slot))return false;
        auto& r=target_[size_t(slot)];
        if(!r.target_active||r.epoch!=epoch||finished_==std::numeric_limits<uint64_t>::max())return false;
        r.target_active=false;++finished_;return true;
    }
private:
    DFlash4SlotLedger draft_;
    std::array<DFlash4TargetEpoch,DFlash4RingGeometry::max_slots> target_{};
    uint64_t admitted_=0,finished_=0;
    bool good(int slot) const noexcept {return valid()&&slot>=0&&slot<geometry().slots;}
};

}
