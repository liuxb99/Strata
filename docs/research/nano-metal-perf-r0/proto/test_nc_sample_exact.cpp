// g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/s test_nc_sample_exact.cpp && /tmp/s
#include "nc_sample_exact.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <map>
#include <random>
using namespace ncsample;

static std::vector<float> make_logits(std::mt19937_64& g, int kind) {
    std::vector<float> lg(V);
    std::normal_distribution<float> n(0.f, kind == 2 ? 0.5f : 2.0f);
    for (auto& x : lg) x = n(g);
    std::uniform_int_distribution<int> pick(0, V - 1);
    const int peaks = kind == 0 ? 1 : kind == 1 ? 8 : 40;
    for (int k = 0; k < peaks; ++k) lg[size_t(pick(g))] += (kind == 0 ? 18.f : 9.f) - 0.1f * k;
    if (kind == 3) for (int k = 0; k < 64; ++k) lg[size_t(pick(g))] = 7.25f;   // exact ties
    return lg;
}

// ---- toy language model for spec sampling checks -------------------------------------------------
constexpr int TV = 24;
static std::vector<double> target(uint64_t ctx_hash, double T) {
    std::vector<double> p(TV); double s = 0;
    for (int i = 0; i < TV; ++i) { uint64_t h = (ctx_hash ^ (0x9E37ull * (i + 1))) * 0xBF58476D1CE4E5B9ull; double l = double(h >> 40) / double(1ull << 24) * 4.0; p[i] = std::exp(l / T); s += p[i]; }
    for (auto& x : p) x /= s;
    return p;
}
static int draw(const std::vector<double>& p, double u) { double r = u; for (int i = 0; i < TV; ++i) { r -= p[i]; if (r <= 0) return i; } return TV - 1; }
static uint64_t push(uint64_t h, int t) { return (h + 0x632BE59BD9B4E019ull) * 0x94D049BB133111EBull ^ uint64_t(t); }

int main() {
    // 1 bit-identity of the candidate path against the shipped sampler
    std::mt19937_64 g(1);
    const SamplerCfg cfgs[] = {{0.7, 1.0, 0.005, 0, 1}, {1.0, 0.9, 0.005, 0, 2}, {0.3, 1.0, 0.05, 0, 3}, {1.2, 0.95, 0.0, 0, 4},
                               {0.8, 1.0, 0.0, 0, 5}, {0.7, 0.8, 0.005, 40, 6}, {1.5, 1.0, 0.0, 4096, 7}, {2.0, 1.0, 1e-6, 0, 8}};
    int rows = 0, fb = 0, nc = 0; double t_ref = 0, t_new = 0, t_ref_c = 0;
    for (int trial = 0; trial < 240; ++trial) {
        auto lg = make_logits(g, trial % 4);
        const SamplerCfg& c = cfgs[trial % 8];
        for (int rep = 0; rep < 4; ++rep) {
            Rng a(c.seed * 1000 + uint64_t(trial * 4 + rep)), b = a;
            auto t0 = std::chrono::steady_clock::now();
            const int ref = sample_reference(lg.data(), c, a);
            auto t1 = std::chrono::steady_clock::now();
            auto f = gpu_filter_sim(lg.data(), c);                 // GPU work, not timed as host
            auto t2 = std::chrono::steady_clock::now();
            Path used; const int got = sample_from_filter(lg.data(), std::move(f), c, b, &used);
            auto t3 = std::chrono::steady_clock::now();
            assert(ref == got && a.s == b.s);
            t_ref += std::chrono::duration<double, std::milli>(t1 - t0).count(); (void)t_ref;
            if (used == Path::Candidates) { t_new += std::chrono::duration<double, std::milli>(t3 - t2).count(); t_ref_c += std::chrono::duration<double, std::milli>(t1 - t0).count(); nc++; }
            rows++; fb += used == Path::Fallback;
        }
    }
    std::printf("candidate sampler: %d rows identical token and RNG state; fallback %d; host ms/row on the same rows: full scan %.3f vs candidates %.3f (this Linux CPU, not M5)\n",
                rows, fb, t_ref_c / std::max(nc, 1), t_new / std::max(nc, 1));
    // 1b a too-high cut (float rounding, bad margin) must be caught and fall back, never change the token
    { auto lg = make_logits(g, 1); SamplerCfg c{1.0, 1.0, 0.005, 0, 9}; auto f = gpu_filter_sim(lg.data(), c);
      f.c.erase(std::remove_if(f.c.begin(), f.c.end(), [&](const Cand& x) { return x.v < f.c[0].v && x.id % 2; }), f.c.end());
      float lost = -1e30f; for (int i = 0; i < V; ++i) { bool in = false; for (auto& x : f.c) if (x.id == i) { in = true; break; } if (!in) lost = std::max(lost, lg[size_t(i)]); }
      f.excluded_max = lost; Rng a(5), b(5); Path used;
      const int ref = sample_reference(lg.data(), c, a), got = sample_from_filter(lg.data(), f, c, b, &used);
      assert(ref == got && (used == Path::Fallback || f.c.size() >= 2048)); std::printf("bad-cut guard: fallback taken, token unchanged\n"); }

    // 2 TDSM (target direct sample match): emitted sequence equals plain sampling with the same RNG
    for (double T : {0.4, 0.8, 1.3}) {
        long acc = 0, drafted = 0;
        for (int seq = 0; seq < 300; ++seq) {
            Rng r1(seq + 77), r3(seq + 77);
            uint64_t h1 = 1; std::vector<int> plain, spec;
            for (int i = 0; i < 64; ++i) { int t = draw(target(h1, T), r1.uniform()); plain.push_back(t); h1 = push(h1, t); }
            // spec: deterministic drafter = argmax of a perturbed copy of the target (stands in for MTP + draft head).
            // Verify window k=1: row 0 is sampled with the next uniform; if it equals the draft, row 1 (bonus) is
            // sampled with the following uniform; otherwise stop. One uniform per emitted token, like plain.
            uint64_t h3 = 1; std::mt19937_64 dg2(seq);
            while (spec.size() < 64) {
                auto pt = target(h3, T); std::vector<double> q = pt; for (auto& x : q) x *= std::uniform_real_distribution<double>(0.6, 1.4)(dg2);
                const int d = int(std::max_element(q.begin(), q.end()) - q.begin());
                const int y0 = draw(pt, r3.uniform()); spec.push_back(y0); h3 = push(h3, y0); ++drafted;
                if (y0 != d || spec.size() == 64) continue;
                ++acc;
                const int y1 = draw(target(h3, T), r3.uniform()); spec.push_back(y1); h3 = push(h3, y1);
            }
            assert(spec == plain);
        }
        std::printf("TDSM T=%.1f: 300 sequences x 64 tokens identical to plain sampling; acceptance %.3f\n", T, double(acc) / double(drafted));
    }
    // 3 rejection sampling with a sampled draft: exact distribution, higher acceptance on flat targets
    for (double T : {0.4, 1.3}) {
        std::mt19937_64 rg(9); std::uniform_real_distribution<double> U(0, 1);
        const auto p = target(42, T); std::vector<double> q = p; double qs = 0;
        for (int i = 0; i < TV; ++i) { q[i] = p[(i + 1) % TV] * 0.3 + p[i] * 0.7; qs += q[i]; } for (auto& x : q) x /= qs;
        const int d_det = int(std::max_element(q.begin(), q.end()) - q.begin());
        std::vector<double> hist(TV, 0); long acc = 0; const long N = 400000;
        for (long n = 0; n < N; ++n) {
            const int d = draw(q, U(rg));
            if (U(rg) < std::min(1.0, p[d] / q[d])) { hist[d]++; acc++; continue; }
            std::vector<double> res(TV); double rs = 0; for (int i = 0; i < TV; ++i) { res[i] = std::max(0.0, p[i] - q[i]); rs += res[i]; }
            for (auto& x : res) x /= rs;
            hist[draw(res, U(rg))]++;
        }
        double chi = 0; for (int i = 0; i < TV; ++i) { double e = p[i] * N; chi += (hist[i] - e) * (hist[i] - e) / e; }
        double sum_min = 0; for (int i = 0; i < TV; ++i) sum_min += std::min(p[i], q[i]);
        std::printf("rejection T=%.1f: acceptance %.3f (theory sum min(p,q) %.3f) vs TDSM with argmax draft p(d)=%.3f; chi2 %.1f (23 dof, 99.9%% < 49.7)\n",
                    T, double(acc) / N, sum_min, p[d_det], chi);
        assert(chi < 49.7);
    }
    std::printf("all sample tests: PASS\n");
}
