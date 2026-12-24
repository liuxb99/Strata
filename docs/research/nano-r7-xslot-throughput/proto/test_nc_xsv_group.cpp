// g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/xsv proto/test_nc_xsv_group.cpp && /tmp/xsv
#include "nc_xsv_group.hpp"
#include <cstdio>
#include <random>
#include <set>
#include <cmath>
#include <cstring>
#include <algorithm>

using namespace xsv;

// toy per-row "expert dot": fixed K order, independent of who else is in the group
static float row_dot(uint32_t expert, uint32_t row, const std::vector<std::vector<float>>& x) {
    float acc = 0.f;
    for (uint32_t k = 0; k < 64; ++k) acc = std::fma(float((expert * 131u + k * 7u) % 17u) - 8.f, x[row][k], acc);
    return acc;
}

int main() {
    std::mt19937 rng(43);
    int fails = 0;
    // A. random routing (uniform and skewed), T = 1..8
    uint64_t batches = 0, dropped_today = 0, spill_groups_max = 0, over64 = 0, skew_spills = 0;
    for (int it = 0; it < 200000; ++it) {
        const uint32_t T = 1 + rng() % 8;
        const bool skew = (it & 1) != 0;   // half the batches use a 24-expert hot set to force sharing
        std::vector<uint32_t> idx;
        for (uint32_t t = 0; t < T; ++t) {
            std::set<uint32_t> row;
            while (row.size() < kTopK) row.insert(skew ? (rng() % 24u) : (rng() % 512u));
            for (uint32_t e : row) idx.push_back(e);
        }
        const auto a = group_spill(idx), b = group_hip_reference(idx), c = group_metal_today(idx);
        bool same = a.size() == b.size();
        for (size_t i = 0; same && i < a.size(); ++i) same = a[i].expert == b[i].expert && a[i].count == b[i].count && a[i].q == b[i].q;
        if (!same || !groups_exact(idx, a)) { ++fails; if (fails < 5) std::printf("FAIL spill grouping T=%u\n", T); }
        if (a.size() > kMaxPairs) ++fails;
        if (a.size() > kSmgrpEntriesToday) ++over64;
        spill_groups_max = std::max<uint64_t>(spill_groups_max, a.size());
        if (!groups_exact(idx, c)) { ++dropped_today; if (T <= 4) { ++fails; std::printf("FAIL today drops at T<=4\n"); } }
        if (a.size() > c.size()) ++skew_spills;
        ++batches;
    }
    std::printf("A grouping: %llu batches, spill==HIP reference and exact in all; max groups %llu (<=80); "
                "batches needing >64 SMGRP entries %llu; today's Metal rule drops pairs in %llu batches (all T>=5); spills %llu\n",
                (unsigned long long)batches, (unsigned long long)spill_groups_max, (unsigned long long)over64,
                (unsigned long long)dropped_today, (unsigned long long)skew_spills);
    // B. per-row invariance: row r's expert outputs are bit-identical whatever other rows share its groups
    std::vector<std::vector<float>> x(8, std::vector<float>(64));
    for (auto& r : x) for (auto& v : r) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    uint64_t checked = 0;
    for (int it = 0; it < 20000; ++it) {
        const uint32_t T = 2 + rng() % 7;
        std::vector<uint32_t> idx;
        for (uint32_t t = 0; t < T; ++t) { std::set<uint32_t> row; while (row.size() < kTopK) row.insert(rng() % 40u); for (uint32_t e : row) idx.push_back(e); }
        const auto g = group_spill(idx);
        for (const auto& grp : g) for (uint32_t c = 0; c < grp.count; ++c) {
            const uint32_t pair = grp.q[c], row = pair / kTopK;
            const float batched = row_dot(grp.expert, row, x), alone = row_dot(idx[pair], row, x);
            if (std::memcmp(&batched, &alone, 4) != 0) ++fails;
            ++checked;
        }
    }
    std::printf("B invariance: %llu (pair,row) results identical alone vs batched\n", (unsigned long long)checked);
    // C. planner
    LiveTable live; for (uint32_t s = 0; s < 4; ++s) { live.rid[s] = 10 + s; live.gen[s] = 1; }
    std::vector<Intent> in;
    for (uint32_t s = 0; s < 4; ++s) in.push_back({{s, 10 + s, 1}, 100 + s, 2, true});
    auto p = plan_round(in, live, 0);
    if (p.rows != 8 || p.seg.size() != 4 || !p.deferred.empty()) { ++fails; std::printf("FAIL plan k1x4\n"); }
    for (uint32_t s = 0; s < 4; ++s) if (p.seg[s].row0 != 2 * s || p.seg[s].rows != 2) ++fails;
    in[2].lease.gen = 0;                                                    // cancelled slot 2 (stale generation)
    p = plan_round(in, live, 0);
    if (p.rows != 6 || p.seg.size() != 3) { ++fails; std::printf("FAIL stale drop\n"); }
    in[2].lease.gen = 1; in[0].rows = 4; in[1].rows = 4; in[3].rows = 3;      // mixed depth 3/3/1/2 = 13 rows
    uint32_t cursor = 0; std::array<int, 4> skipped{}, maxskip{};
    for (int r = 0; r < 1000; ++r) {
        p = plan_round(in, live, cursor);
        std::array<bool, 4> served{};
        for (auto& s : p.seg) served[s.lease.slot] = true;
        for (uint32_t s = 0; s < 4; ++s) { skipped[s] = served[s] ? 0 : skipped[s] + 1; maxskip[s] = std::max(maxskip[s], skipped[s]); }
        if (p.rows > kMaxRows) ++fails;
        cursor = p.deferred.empty() ? (cursor + 1) & 3u : p.deferred.front();
    }
    std::printf("C planner: k1x4 -> 8 rows/4 segments; stale lease dropped; mixed depth 4/4/2/3 rows: max consecutive skips %d %d %d %d\n",
                maxskip[0], maxskip[1], maxskip[2], maxskip[3]);
    for (int m : maxskip) if (m > 1) ++fails;
    std::printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
