// Host contract for a FUTURE single-dispatch Nano plain-decode row batch.
// It describes independent logical arenas; current B1 has separate Metal
// buffers and does not submit this descriptor to the legacy sequence kernels.
#pragma once
#include "nc_slot_lifecycle.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
namespace ncslot {
enum class Phase : uint8_t { Prefill, PlainDecode, Draft, Verify, Error };
constexpr uint32_t VOCAB = 262144;
struct Geometry {
    uint32_t slots, maxctx, gdp_layers;
};
struct SlotView {
    uint32_t slot;
    uint64_t owner_id, lease_generation;
    uint32_t next_position, context_limit;
    Phase phase;
    bool ready, fence_complete;
};
struct RowRequest {
    uint32_t slot, token, position;
    uint64_t lease_generation;
};
// Per-layer K, V, indexer arenas are separate; base offsets are bytes inside
// their respective arrays. GDP conv/recurrent arrays include all GDP layers.
// The row position is independent; T in the old kernels is NOT this row count.
struct alignas(16) DecodeRowV1 {
    uint32_t slot, token, position, context_limit;
    uint64_t k_base, v_base, indexer_base, conv_base, recurrent_base;
    uint64_t lease_generation;
};
static_assert(sizeof(DecodeRowV1)==64 && alignof(DecodeRowV1)==16);
static_assert(offsetof(DecodeRowV1,k_base)==16 && offsetof(DecodeRowV1,lease_generation)==56);
struct ArenaLayout {
    uint64_t k_slot_stride, v_slot_stride, indexer_slot_stride, conv_slot_stride, recurrent_slot_stride;
    uint64_t bytes_k_per_layer, bytes_v_per_layer, bytes_indexer_per_layer, bytes_conv, bytes_recurrent;
};
inline bool mul(uint64_t a,uint64_t b,uint64_t& out) {
    if(a && b>std::numeric_limits<uint64_t>::max()/a) return false;
    out=a*b; return true;
}
inline std::optional<ArenaLayout> arena_layout(Geometry g) {
    if(!g.slots || g.slots>4 || !g.maxctx || !g.gdp_layers || g.gdp_layers>128) return std::nullopt;
    ArenaLayout a{};
    if(!mul(g.maxctx,256ull*2,a.k_slot_stride) || !mul(g.maxctx,256ull*2,a.v_slot_stride)
       || !mul(g.maxctx,128ull*2,a.indexer_slot_stride)
       || !mul(g.gdp_layers,16896ull*3*4,a.conv_slot_stride)
       || !mul(g.gdp_layers,196608ull*4,a.recurrent_slot_stride)
       || !mul(g.slots,a.k_slot_stride,a.bytes_k_per_layer)
       || !mul(g.slots,a.v_slot_stride,a.bytes_v_per_layer)
       || !mul(g.slots,a.indexer_slot_stride,a.bytes_indexer_per_layer)
       || !mul(g.slots,a.conv_slot_stride,a.bytes_conv)
       || !mul(g.slots,a.recurrent_slot_stride,a.bytes_recurrent)) return std::nullopt;
    return a;
}
inline std::optional<std::vector<DecodeRowV1>> make_decode_rows(
    Geometry g,std::span<const SlotView> views,std::span<const RowRequest> requests) {
    const auto a=arena_layout(g);
    if(!a||requests.empty()||requests.size()>g.slots||views.size()!=g.slots) return std::nullopt;
    std::array<const SlotView*,4> indexed{};
    uint64_t weight_owner=0;
    for(const auto& s:views) {
        if(s.slot>=g.slots||indexed[s.slot]||!s.owner_id||!s.context_limit||s.context_limit>g.maxctx
           ||s.next_position>s.context_limit) return std::nullopt;
        if(weight_owner&&weight_owner!=s.owner_id) return std::nullopt;
        weight_owner=s.owner_id; indexed[s.slot]=&s;
    }
    unsigned selected=0;
    std::vector<DecodeRowV1> rows;
    rows.reserve(requests.size());
    for(const auto& r:requests) {
        if(r.slot>=g.slots||r.token>=VOCAB||(selected&(1u<<r.slot))) return std::nullopt;
        selected|=1u<<r.slot;
        const auto& s=*indexed[r.slot];
        if(s.phase!=Phase::PlainDecode||!s.ready||!s.fence_complete||!s.lease_generation
          ||s.lease_generation!=r.lease_generation||s.next_position!=r.position||r.position>=s.context_limit) return std::nullopt;
        const uint64_t i=r.slot;
        rows.push_back({r.slot,r.token,r.position,s.context_limit,i*a->k_slot_stride,i*a->v_slot_stride,
                        i*a->indexer_slot_stride,i*a->conv_slot_stride,i*a->recurrent_slot_stride,r.lease_generation});
    }
    return rows;
}
enum class FenceStatus : uint8_t { Completed, ErrorFenced, Unknown };
enum class BatchDisposition : uint8_t { CommitRows, InvalidateRows, PoisonRows };
struct RowReceipt {
    uint32_t slot, position, sampled_token;
    uint64_t lease_generation;
    bool output_valid;
};
// A shared command buffer may partially write states before an error. No
// commits on missing/duplicate/mismatched receipts. Error with verified fence
// requires all participating rows to reset; unknown completion means no reuse.
inline BatchDisposition classify_completion(std::span<const DecodeRowV1> rows,
    FenceStatus fence,std::span<const RowReceipt> receipts) {
    if(fence==FenceStatus::Unknown) return BatchDisposition::PoisonRows;
    if(fence==FenceStatus::ErrorFenced||rows.empty()||receipts.size()!=rows.size())
        return BatchDisposition::InvalidateRows;
    unsigned expected=0;
    for(const auto& x:rows) {
        if(x.slot>=4||!x.lease_generation||x.token>=VOCAB||x.position>=x.context_limit||(expected&(1u<<x.slot)))
            return BatchDisposition::InvalidateRows;
        expected|=1u<<x.slot;
    }
    unsigned seen=0;
    for(const auto& r:receipts) {
        if(r.slot>=4||!r.output_valid||r.sampled_token>=VOCAB||(seen&(1u<<r.slot)))
            return BatchDisposition::InvalidateRows;
        seen|=1u<<r.slot;
        auto it=std::find_if(rows.begin(),rows.end(),[&](const DecodeRowV1& x){return x.slot==r.slot;});
        if(it==rows.end()||it->position!=r.position||it->lease_generation!=r.lease_generation)
            return BatchDisposition::InvalidateRows;
    }
    return BatchDisposition::CommitRows;
}

// Host resource inventories use opaque identity values. Weight handles are
// expected to be exactly shared, while no writable handle may alias *any*
// writable or immutable handle in another slot, even under another field name.
inline bool valid_handle_inventory(std::span<const uintptr_t> weights,std::span<const uintptr_t> writable) {
    for(size_t i=0;i<writable.size();++i) {
        const auto h=writable[i];
        if(!h) continue; // optional native buffers may be absent
        if(std::find(weights.begin(),weights.end(),h)!=weights.end()) return false;
        if(std::find(writable.begin(),writable.begin()+i,h)!=writable.begin()+i) return false;
    }
    return true;
}
inline bool disjoint_writable(std::span<const uintptr_t> shared_weights,
    std::span<const uintptr_t> a,std::span<const uintptr_t> b) {
    if(!valid_handle_inventory(shared_weights,a)||!valid_handle_inventory(shared_weights,b)) return false;
    for(const auto h:a) if(h&&std::find(b.begin(),b.end(),h)!=b.end()) return false;
    return true;
}
} // namespace ncslot
