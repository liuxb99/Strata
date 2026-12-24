// R3 isolated prototype (research only, not built by the engine).
// Cross-slot decode batch planner for Nano Metal: several execution slots share ONE
// read of the read-only trunk/expert weights per forward, while every slot keeps its
// own KV, indexer cache, GDP conv/recurrent state and rollback history.
//
// Design choice vs B2 (nc_slot_row_abi.hpp ArenaLayout): instead of a new contiguous
// arena (needs re-allocation and still assumes 512 B fp16 KV rows), each slot publishes
// a table of the device addresses (MTLBuffer.gpuAddress) of the buffers it already owns.
// No buffer is copied or re-allocated, no weight copy is made. Kernels read the row's
// slot table to find its state. Opaque uint64 handles here; zero = absent.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ncxslot {
constexpr uint32_t kSlots = 4, kDsaLayers = 8, kGdpLayers = 32, kMaxRows = 8, kVocab = 262144;
constexpr uint32_t kTopK = 10, kExperts = 512, kMaxWindow = 5;   // DMTP5: k<=4 drafts + 1

enum class Phase : uint8_t { Idle, Prefill, PlainDecode, Verify, Error };

struct alignas(16) SlotTableV1 {                  // one per slot, 8*28 + 16 = 240 B
    uint64_t k[kDsaLayers], v[kDsaLayers], ik[kDsaLayers];
    uint64_t conv, rec, rhist, chist;           // CONVALL, RECALL, RHIST, CHIST of that slot
    uint32_t maxctx, kv_row_bytes;              // 144 (Q4_0) or 512 (fp16)
    uint64_t lease_generation;
};
static_assert(sizeof(SlotTableV1) == 240);

struct alignas(16) XRowV1 {                       // one per batch row, 32 B
    uint32_t slot, token, position, n_keys;     // n_keys = position + 1 (causal, own cache)
    uint32_t row_in_slot, slot_rows, slot_row0, flags;
};
static_assert(sizeof(XRowV1) == 32);
enum : uint32_t { kUseIndexer = 1u, kKeepHist = 2u, kVerifyRow = 4u };

struct Intent {                                   // what a slot thread wants this tick
    uint32_t slot;
    Phase phase;
    uint32_t position;                          // position of tokens[0]
    uint32_t ntok;                              // 1 plain, k+1 verify
    std::array<uint32_t, kMaxWindow> tokens;
    uint64_t lease_generation;
};

struct Plan {
    std::vector<XRowV1> rows;
    uint32_t next_cursor = 0;                   // first slot to consider next tick
    uint32_t served_mask = 0, deferred_mask = 0;
};

inline bool valid_tables(std::span<const SlotTableV1> t, std::string& why) {
    std::vector<uint64_t> seen;
    for (size_t s = 0; s < t.size(); ++s) {
        const auto& x = t[s];
        if (x.kv_row_bytes != 144 && x.kv_row_bytes != 512) { why = "kv_row_bytes"; return false; }
        if (!x.maxctx || !x.conv || !x.rec || !x.lease_generation) { why = "missing state"; return false; }
        auto add = [&](uint64_t h) {
            if (!h) return true;
            if (std::find(seen.begin(), seen.end(), h) != seen.end()) return false;
            seen.push_back(h); return true;
        };
        for (uint32_t l = 0; l < kDsaLayers; ++l)
            if (!x.k[l] || !x.v[l] || !x.ik[l] || !add(x.k[l]) || !add(x.v[l]) || !add(x.ik[l])) { why = "dsa alias/missing"; return false; }
        if (!add(x.conv) || !add(x.rec) || !add(x.rhist) || !add(x.chist)) { why = "state alias"; return false; }
    }
    return true;
}

// Whole windows only (a verify window is never split: GDP recurrence and the causal mask
// run inside the slot). Round-robin from cursor; a slot that does not fit is served first
// next tick, so with every window <= kMaxRows no slot waits more than one extra tick.
inline std::optional<Plan> plan_batch(std::span<const SlotTableV1> tables, std::span<const Intent> intents,
                                      uint32_t cursor, std::string& why, uint32_t max_rows = kMaxRows) {
    if (!valid_tables(tables, why)) return std::nullopt;
    if (max_rows == 0 || max_rows > kMaxRows || tables.size() > kSlots) { why = "geometry"; return std::nullopt; }
    std::array<const Intent*, kSlots> by{};
    for (const auto& i : intents) {
        if (i.slot >= tables.size() || by[i.slot]) { why = "slot"; return std::nullopt; }
        if (i.phase != Phase::PlainDecode && i.phase != Phase::Verify) { why = "phase"; return std::nullopt; }
        if (i.ntok == 0 || i.ntok > kMaxWindow || (i.phase == Phase::PlainDecode && i.ntok != 1)) { why = "ntok"; return std::nullopt; }
        const auto& t = tables[i.slot];
        if (i.lease_generation != t.lease_generation) { why = "stale lease"; return std::nullopt; }
        if (uint64_t(i.position) + i.ntok > t.maxctx) { why = "context"; return std::nullopt; }
        for (uint32_t k = 0; k < i.ntok; ++k) if (i.tokens[k] >= kVocab) { why = "token"; return std::nullopt; }
        by[i.slot] = &i;
    }
    Plan p;
    const uint32_t n = uint32_t(tables.size());
    bool first_deferred = true;
    p.next_cursor = (cursor + 1) % std::max<uint32_t>(n, 1);
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t s = (cursor + j) % n;
        const Intent* i = by[s];
        if (!i) continue;
        if (p.rows.size() + i->ntok > max_rows) {
            p.deferred_mask |= 1u << s;
            if (first_deferred) { p.next_cursor = s; first_deferred = false; }
            continue;
        }
        const uint32_t r0 = uint32_t(p.rows.size());
        for (uint32_t k = 0; k < i->ntok; ++k) {
            const uint32_t pos = i->position + k;
            uint32_t f = (pos + 1 > 2048u) ? kUseIndexer : 0u;   // nc_engine.mm fast_dsa: pos0 + T > 2048
            if (i->phase == Phase::Verify) f |= kVerifyRow | kKeepHist;
            p.rows.push_back({s, i->tokens[k], pos, pos + 1, k, i->ntok, r0, f});
        }
        p.served_mask |= 1u << s;
    }
    if (p.rows.empty() && !intents.empty()) { why = "window larger than batch"; return std::nullopt; }
    return p;
}

// Cross-row expert grouping for ONE MoE layer (generalises nc_route2_dedup, T<=4 today).
// idx[r*10+k] = expert of row r, rank k. A row never repeats an expert, so a group holds at
// most `rows` items; the kernel's SmallExpGroup.q[4] silently drops a 5th item (nc_kernels.metal
// 2840-2845 "if (c < 4u)"), so raising T past 4 without widening q[] would lose expert outputs.
struct Group { uint32_t expert, count; std::array<uint32_t, kMaxRows> item; };
inline std::optional<std::vector<Group>> group_experts(std::span<const int32_t> idx, uint32_t rows, std::string& why) {
    if (rows == 0 || rows > kMaxRows || idx.size() != size_t(rows) * kTopK) { why = "shape"; return std::nullopt; }
    std::array<int16_t, kExperts> slot_of; slot_of.fill(-1);
    std::vector<Group> g;
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t row_seen = 0;
        for (uint32_t k = 0; k < kTopK; ++k) {
            const int32_t e = idx[r * kTopK + k];
            if (e < 0 || e >= int32_t(kExperts)) { why = "expert id"; return std::nullopt; }
            const int16_t f = slot_of[size_t(e)];
            if (f >= 0 && g[size_t(f)].count && g[size_t(f)].item[g[size_t(f)].count - 1] / kTopK == r) { why = "duplicate in row"; return std::nullopt; }
            if (f < 0) { slot_of[size_t(e)] = int16_t(g.size()); g.push_back({uint32_t(e), 1u, {}}); g.back().item[0] = r * kTopK + k; }
            else {
                auto& x = g[size_t(f)];
                if (x.count >= kMaxRows) { why = "group overflow"; return std::nullopt; }   // never drop silently
                x.item[x.count++] = r * kTopK + k;
            }
            ++row_seen;
        }
        (void)row_seen;
    }
    return g;
}
} // namespace ncxslot
