// R4 isolated prototype (research only, not built by the engine).
// Bit-identical replacement for the Metal host sampler (nc_engine.mm 3965-4008 sample_token):
// a GPU pass selects a candidate SUPERSET of everything sample_token can keep, the host runs the
// SAME double-precision math on that small set, and a cheap host check proves the superset was
// sufficient (otherwise it falls back to the full scan). Same RNG stream, same token, no 262,144
// element partial_sort and no 1 MiB index vector per token.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace ncsample {
constexpr int V = 262144;
struct SamplerCfg { double temperature = 0.0, top_p = 1.0, min_p = 0.005; int top_k = 0; uint64_t seed = 42; };
struct Rng {                                     // copied from nc_engine.mm 3953-3962
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
    double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// ---- reference: verbatim logic of nc_engine.mm sample_token -----------------------------------
inline int sample_reference(const float* lg, const SamplerCfg& c, Rng& rng) {
    if (c.temperature <= 0.0) { int bi = 0; float bv = lg[0]; for (int i = 1; i < V; ++i) if (lg[i] > bv) { bv = lg[i]; bi = i; } return bi; }
    const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + ncand, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    const double lmax = lg[idx[0]];
    std::vector<double> p(ncand); double sum = 0.0;
    for (int i = 0; i < ncand; ++i) { p[i] = std::exp((double(lg[idx[i]]) - lmax) / c.temperature); sum += p[i]; }
    int keep = ncand;
    for (int i = 0; i < ncand; ++i) if (p[i] / p[0] < c.min_p) { keep = i; break; }
    keep = std::max(keep, 1);
    double ksum = 0.0; for (int i = 0; i < keep; ++i) ksum += p[i];
    if (c.top_p < 1.0) {
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) { acc += p[i] / ksum; if (acc >= c.top_p) { keep = i + 1; break; } }
        ksum = 0.0; for (int i = 0; i < keep; ++i) ksum += p[i];
    }
    double r = rng.uniform() * ksum;
    for (int i = 0; i < keep; ++i) { r -= p[i]; if (r <= 0.0) return idx[i]; }
    return idx[keep - 1];
}

// ---- what the GPU pass returns -----------------------------------------------------------------
struct Cand { float v; int id; };
struct GpuFilterOut {
    std::vector<Cand> c;          // every logit >= cut (unsorted, as an atomic compaction would leave it)
    float cut = 0, excluded_max = -std::numeric_limits<float>::infinity();
    float lmax = 0; bool overflow = false;
};
// Cut the GPU should use: the higher of (a) the ncand-th largest logit (radix select; with min_p == 0
// the whole top_k / 2048 pool is needed because ksum sums it) and (b) lmax + T*ln(min_p) - margin.
// Simulated on the CPU here; the Metal version is a histogram select plus an atomic compaction.
inline GpuFilterOut gpu_filter_sim(const float* lg, const SamplerCfg& c, size_t cap = 4096) {
    GpuFilterOut o;
    o.lmax = *std::max_element(lg, lg + V);                       // = nc_argmax1/2 value
    const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;
    // radix select (2-3 histogram passes over the 1 MiB row): the ncand-th largest value. Only the top
    // ncand can ever be kept, so the cut never needs to go below it.
    std::vector<float> t(lg, lg + V);
    std::nth_element(t.begin(), t.begin() + (ncand - 1), t.end(), std::greater<float>());
    o.cut = t[size_t(ncand - 1)];
    if (c.min_p > 0.0)                                            // min_p usually cuts far higher
        o.cut = std::max(o.cut, float(double(o.lmax) + c.temperature * std::log(c.min_p) - 1e-3));
    for (int i = 0; i < V; ++i) {
        if (lg[i] >= o.cut) { if (o.c.size() < cap) o.c.push_back({lg[i], i}); else o.overflow = true; }
        else o.excluded_max = std::max(o.excluded_max, lg[i]);   // atomic max over ordered float bits
    }
    return o;
}

// ---- host part: same math on the candidates, plus the sufficiency proof --------------------------
enum class Path : uint8_t { Candidates, Fallback };
inline int sample_from_filter(const float* lg, GpuFilterOut f, const SamplerCfg& c, Rng& rng, Path* used = nullptr) {
    if (c.temperature <= 0.0) { if (used) *used = Path::Candidates; return sample_reference(lg, c, rng); }
    const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;
    std::sort(f.c.begin(), f.c.end(), [](const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); });
    const int have = int(f.c.size());
    bool ok = !f.overflow && have > 0 && f.c[0].v == f.lmax;
    if (ok && have < ncand) {
        // sample_reference would also look at element `have` (the largest excluded logit). It is
        // harmless only if min_p cuts it: p = exp((x - lmax)/T) computed exactly as the reference does.
        const double pe = std::exp((double(f.excluded_max) - double(f.lmax)) / c.temperature);
        ok = (c.min_p > 0.0) && (pe / 1.0 < c.min_p);
    }
    if (!ok) { if (used) *used = Path::Fallback; return sample_reference(lg, c, rng); }
    if (used) *used = Path::Candidates;
    const int n = std::min(have, ncand);
    const double lmax = f.c[0].v;
    std::vector<double> p(size_t(n) + 1);
    for (int i = 0; i < n; ++i) p[size_t(i)] = std::exp((double(f.c[size_t(i)].v) - lmax) / c.temperature);
    int keep = (n < ncand) ? n : ncand;                         // elements beyond n are proven < min_p
    for (int i = 0; i < n; ++i) if (p[size_t(i)] / p[0] < c.min_p) { keep = i; break; }
    keep = std::max(keep, 1);
    double ksum = 0.0; for (int i = 0; i < keep; ++i) ksum += p[size_t(i)];
    if (c.top_p < 1.0) {
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) { acc += p[size_t(i)] / ksum; if (acc >= c.top_p) { keep = i + 1; break; } }
        ksum = 0.0; for (int i = 0; i < keep; ++i) ksum += p[size_t(i)];
    }
    double r = rng.uniform() * ksum;
    for (int i = 0; i < keep; ++i) { r -= p[size_t(i)]; if (r <= 0.0) return f.c[size_t(i)].id; }
    return f.c[size_t(keep - 1)].id;
}
} // namespace ncsample
