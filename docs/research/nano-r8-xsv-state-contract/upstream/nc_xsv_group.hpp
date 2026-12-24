// R7 research prototype (CPU only, not built into the engine).
// 1) MoE verify-window grouping for up to 8 rows (80 token-expert pairs), with the spill rule of
//    the upstream HIP kernel k_group_verify_hip (engine/src/nemochonk/ncx/ncx_hip_experts_dedup.cuh:71-101):
//    a full group (4 pairs) is skipped by the search, so a 5th pair of the same expert opens a new group.
//    Metal today (nc_kernels.metal nc_route2_dedup / nc_moe_dedup_small) drops the 5th..8th pair
//    (`if (c < 4u)`), which is unreachable at T<=4 but silently wrong at T>=5.
// 2) Lockstep cross-slot verify planner: whole windows only, <=8 rows, lease generation checks.
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace xsv {

constexpr uint32_t kTopK = 10, kMaxRows = 8, kMaxPairs = kTopK * kMaxRows;  // 80
constexpr uint32_t kGroupCap = 4;                    // SmallExpGroup::q[4] is kept unchanged
constexpr uint32_t kSmgrpEntriesToday = 64;          // SMGRP = nb(64 * 24) in nc_engine.mm alloc_fast()

struct Group { uint32_t expert = 0, count = 0; std::array<uint32_t, kGroupCap> q{}; };

// Metal semantics of today (bug reproduction): pairs beyond the 4th of one expert are dropped.
inline std::vector<Group> group_metal_today(const std::vector<uint32_t>& idx) {
    std::vector<Group> g; std::array<int, 512> slot_of; slot_of.fill(-1);
    for (uint32_t i = 0; i < idx.size(); ++i) {
        const uint32_t e = idx[i];
        if (slot_of[e] < 0) { slot_of[e] = int(g.size()); Group n; n.expert = e; n.count = 1; n.q[0] = i; g.push_back(n); }
        else { auto& x = g[size_t(slot_of[e])]; if (x.count < 4u) x.q[x.count++] = i; }
    }
    return g;
}

// Proposed: same O(n) slot_of lookup as nc_route2_dedup, but slot_of points at the expert's newest
// group and a full group spills into a fresh one (identical outcome to the HIP linear search).
inline std::vector<Group> group_spill(const std::vector<uint32_t>& idx) {
    std::vector<Group> g; std::array<int, 512> slot_of; slot_of.fill(-1);
    for (uint32_t i = 0; i < idx.size(); ++i) {
        const uint32_t e = idx[i];
        const int f = slot_of[e];
        if (f < 0 || g[size_t(f)].count == kGroupCap) {
            slot_of[e] = int(g.size()); Group n; n.expert = e; n.count = 1; n.q[0] = i; g.push_back(n);
        } else { auto& x = g[size_t(f)]; x.q[x.count++] = i; }
    }
    return g;
}

// Reference = the HIP k_group_verify_hip loop, line for line.
inline std::vector<Group> group_hip_reference(const std::vector<uint32_t>& idx) {
    std::vector<Group> g;
    for (uint32_t i = 0; i < idx.size(); ++i) {
        int found = -1;
        for (size_t k = 0; k < g.size(); ++k) if (g[k].expert == idx[i] && g[k].count < 4) { found = int(k); break; }
        if (found >= 0) { auto& x = g[size_t(found)]; x.q[x.count++] = i; }
        else { Group n; n.expert = idx[i]; n.count = 1; n.q[0] = i; g.push_back(n); }
    }
    return g;
}

// Every pair exactly once, count in 1..4, a row never routes one expert twice.
inline bool groups_exact(const std::vector<uint32_t>& idx, const std::vector<Group>& g) {
    std::vector<int> seen(idx.size(), 0);
    for (const auto& x : g) {
        if (!x.count || x.count > kGroupCap) return false;
        for (uint32_t c = 0; c < x.count; ++c) { const uint32_t i = x.q[c]; if (i >= idx.size() || idx[i] != x.expert) return false; ++seen[i]; }
    }
    for (int s : seen) if (s != 1) return false;
    return true;
}

// ---------------- lockstep planner ----------------
struct Lease { uint32_t slot = 0; uint64_t rid = 0, gen = 0; };
struct Intent { Lease lease; uint32_t pos0 = 0, rows = 0; bool spec = false; };   // rows = k+1 (verify) or 1 (plain)
struct Segment { Lease lease; uint32_t row0 = 0, rows = 0, pos0 = 0; };
struct Plan { std::vector<Segment> seg; uint32_t rows = 0; std::vector<uint32_t> deferred; };
struct LiveTable { std::array<uint64_t, 4> rid{}, gen{}; uint32_t maxctx = 262144; };

// cursor = slot that was deferred first last round; whole windows only; reject stale or invalid intents.
inline Plan plan_round(const std::vector<Intent>& in, const LiveTable& live, uint32_t cursor) {
    Plan p; std::array<bool, 4> used{};
    for (uint32_t step = 0; step < 4; ++step) {
        const uint32_t s = (cursor + step) & 3u;
        for (const auto& it : in) {
            if (it.lease.slot != s) continue;
            if (used[s]) return {};                                           // two intents of one slot
            const bool ok = it.lease.rid && live.rid[s] == it.lease.rid && live.gen[s] == it.lease.gen &&
                            it.rows >= 1 && it.rows <= 4 && uint64_t(it.pos0) + it.rows <= live.maxctx;
            if (!ok) continue;                                                // stale/cancelled: dropped, not batched
            used[s] = true;
            if (p.rows + it.rows > kMaxRows) { p.deferred.push_back(s); continue; }
            p.seg.push_back({it.lease, p.rows, it.rows, it.pos0}); p.rows += it.rows;
        }
    }
    return p;
}

}  // namespace xsv
