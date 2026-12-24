// g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/t test_nc_xslot_batch.cpp && /tmp/t
#include "nc_xslot_batch.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace ncxslot;

static SlotTableV1 table(uint32_t s, uint32_t row_bytes = 144) {
    SlotTableV1 t{};
    uint64_t base = 0x100000000ull * (s + 1);
    for (uint32_t l = 0; l < kDsaLayers; ++l) { t.k[l] = base + 3 * l + 1; t.v[l] = base + 3 * l + 2; t.ik[l] = base + 3 * l + 3; }
    t.conv = base + 100; t.rec = base + 101; t.rhist = base + 102; t.chist = base + 103;
    t.maxctx = 262144; t.kv_row_bytes = row_bytes; t.lease_generation = 7 + s;
    return t;
}
static Intent plain(uint32_t s, uint32_t pos, uint32_t tok) { return {s, Phase::PlainDecode, pos, 1, {tok}, 7 + s}; }
static Intent verify(uint32_t s, uint32_t pos, uint32_t n) { Intent i{s, Phase::Verify, pos, n, {}, 7 + s}; for (uint32_t k = 0; k < n; ++k) i.tokens[k] = 100 + k; return i; }

// ---- toy model with the engine's batch-invariant reduction order -------------------------
// Mirrors the property read from nc_multi_gemv6_gguf (each row's accumulator walks the same
// K order whatever NT is) and nc_moe_combine (rank order 0..9 per row). If every per-row
// reduction keeps its own order, a row's bits cannot depend on which other rows share the batch.
constexpr int K = 64, H = 16;
struct Toy { std::vector<float> trunk, experts; };
static Toy toy() { std::mt19937 g(5); std::normal_distribution<float> n(0, 0.2f); Toy t;
    t.trunk.resize(K * K); for (auto& x : t.trunk) x = n(g);
    t.experts.resize(size_t(kExperts) * H * K); for (auto& x : t.experts) x = n(g); return t; }
static void gemv_rows(const std::vector<float>& W, const float* x, float* y, int rows) {
    for (int o = 0; o < K; ++o) {                 // weight row read once for all rows (shared read)
        float acc[kMaxRows] = {};
        for (int c = 0; c < K; ++c) for (int r = 0; r < rows; ++r) acc[r] += W[o * K + c] * x[r * K + c];
        for (int r = 0; r < rows; ++r) y[r * K + o] = acc[r];
    }
}
static std::vector<float> forward(const Toy& t, std::vector<float> x, int rows, const std::vector<int32_t>& idx) {
    std::vector<float> h(size_t(rows) * K); gemv_rows(t.trunk, x.data(), h.data(), rows);
    std::string why; auto g = group_experts(idx, uint32_t(rows), why); assert(g);
    std::vector<float> ye(size_t(rows) * kTopK * H, 0.f);
    for (const auto& grp : *g)                    // one expert read serves every row in the group
        for (int j = 0; j < H; ++j) {
            const float* w = &t.experts[(size_t(grp.expert) * H + j) * K];
            for (uint32_t q = 0; q < grp.count; ++q) {
                const uint32_t it = grp.item[q], r = it / kTopK; float a = 0;
                for (int c = 0; c < K; ++c) a += w[c] * h[r * K + c];
                ye[size_t(it) * H + j] = a;
            }
        }
    std::vector<float> out(size_t(rows) * H, 0.f);
    for (int r = 0; r < rows; ++r) for (int j = 0; j < H; ++j) { float s = 0; for (uint32_t k = 0; k < kTopK; ++k) s += (0.1f + k) * ye[(size_t(r) * kTopK + k) * H + j]; out[r * H + j] = s; }
    return out;
}

int main() {
    std::string why;
    std::vector<SlotTableV1> T = {table(0), table(1), table(2), table(3)};
    // 1 aliasing across slots is refused
    { auto bad = T; bad[1].rec = bad[0].rec; assert(!valid_tables(bad, why) && why == "state alias"); }
    { auto bad = T; bad[2].kv_row_bytes = 256; assert(!valid_tables(bad, why)); }
    // 2 four plain slots -> 4 rows, contiguous, own positions
    { std::vector<Intent> in = {plain(0, 10, 1), plain(1, 5000, 2), plain(2, 0, 3), plain(3, 200000, 4)};
      auto p = plan_batch(T, in, 0, why); assert(p && p->rows.size() == 4 && p->served_mask == 15);
      assert(p->rows[1].position == 5000 && (p->rows[1].flags & kUseIndexer) && !(p->rows[0].flags & kUseIndexer));
      assert(p->rows[3].n_keys == 200001); }
    // 3 four verify windows k=1 -> 8 rows = kernel limit, windows never split
    { std::vector<Intent> in = {verify(0, 10, 2), verify(1, 20, 2), verify(2, 30, 2), verify(3, 40, 2)};
      auto p = plan_batch(T, in, 0, why); assert(p && p->rows.size() == 8);
      for (size_t r = 0; r < 8; ++r) { assert(p->rows[r].slot == r / 2 && p->rows[r].row_in_slot == r % 2 && p->rows[r].slot_row0 == (r / 2) * 2); } }
    // 4 fairness with k=2 windows (3 rows each, 12 > 8): every slot served within 2 ticks
    { uint32_t cur = 0, waited[4] = {}, maxwait = 0;
      for (int tick = 0; tick < 1000; ++tick) {
        std::vector<Intent> in = {verify(0, 10, 3), verify(1, 20, 3), verify(2, 30, 3), verify(3, 40, 3)};
        auto p = plan_batch(T, in, cur, why); assert(p && p->rows.size() == 6);
        for (uint32_t s = 0; s < 4; ++s) { if (p->served_mask >> s & 1) waited[s] = 0; else maxwait = std::max(maxwait, ++waited[s]); }
        cur = p->next_cursor; }
      assert(maxwait <= 1); std::printf("fairness k=2 x4 slots: max consecutive skips %u\n", maxwait); }
    // 5 refusals: stale lease, prefill, context, duplicate slot
    { auto i = plain(1, 1, 1); i.lease_generation = 99; std::vector<Intent> in = {i}; assert(!plan_batch(T, in, 0, why) && why == "stale lease"); }
    { Intent i = plain(0, 1, 1); i.phase = Phase::Prefill; std::vector<Intent> in = {i}; assert(!plan_batch(T, in, 0, why) && why == "phase"); }
    { std::vector<Intent> in = {plain(0, 262143, 1)}; assert(plan_batch(T, in, 0, why)); in = {verify(0, 262143, 2)}; assert(!plan_batch(T, in, 0, why) && why == "context"); }
    { std::vector<Intent> in = {plain(0, 1, 1), plain(0, 2, 1)}; assert(!plan_batch(T, in, 0, why) && why == "slot"); }
    // 6 expert grouping: overflow guard, 8 rows all choosing one expert set
    { std::vector<int32_t> idx(80); for (int r = 0; r < 8; ++r) for (int k = 0; k < 10; ++k) idx[r * 10 + k] = k;
      auto g = group_experts(idx, 8, why); assert(g && g->size() == 10 && (*g)[0].count == 8);
      idx[1] = 0; assert(!group_experts(idx, 8, why) && why == "duplicate in row"); }
    // 6b the shipped q[4] capacity: a 5-row batch sharing one expert would need item 5
    { std::vector<int32_t> idx(50); for (int r = 0; r < 5; ++r) for (int k = 0; k < 10; ++k) idx[r * 10 + k] = k;
      auto g = group_experts(idx, 5, why); assert(g && (*g)[0].count == 5);
      std::printf("rows=5 sharing expert 0: group count %u > SmallExpGroup.q[4] capacity -> kernel must widen q[] before T>4\n", (*g)[0].count); }
    // 7 batch invariance: each row's bits equal its solo run, under random routing
    { Toy t = toy(); std::mt19937 g(11); std::normal_distribution<float> n(0, 1); size_t checked = 0;
      for (int trial = 0; trial < 200; ++trial) {
        const int rows = 1 + trial % 8;
        std::vector<float> x(size_t(rows) * K); for (auto& v : x) v = n(g);
        std::vector<int32_t> idx(size_t(rows) * kTopK);
        for (int r = 0; r < rows; ++r) { std::vector<int32_t> e(kExperts); for (int i = 0; i < int(kExperts); ++i) e[i] = i;
            std::shuffle(e.begin(), e.end(), g); for (int k = 0; k < 10; ++k) idx[r * 10 + k] = (trial % 3 == 0) ? k * 7 + (r % 2) : e[k]; }
        auto batch = forward(t, x, rows, idx);
        for (int r = 0; r < rows; ++r) {
            std::vector<float> xr(x.begin() + r * K, x.begin() + (r + 1) * K);
            std::vector<int32_t> ir(idx.begin() + r * 10, idx.begin() + (r + 1) * 10);
            auto solo = forward(t, xr, 1, ir);
            assert(std::memcmp(solo.data(), batch.data() + r * H, H * sizeof(float)) == 0); ++checked; } }
      std::printf("batch invariance: %zu rows bit-identical to solo (toy, same reduction order)\n", checked); }
    // 8 table sizes: pointer table vs B2 arena assumption
    { const double q4 = 8.0 * 2 * 262144 * 144 / (1 << 30), fp16 = 8.0 * 2 * 262144 * 512 / (1 << 30);
      std::printf("per-slot DSA K+V at 256K: Q4 %.3f GiB vs B2 ArenaLayout fp16 assumption %.3f GiB\n", q4, fp16); }
    std::printf("all xslot tests: PASS\n");
}
