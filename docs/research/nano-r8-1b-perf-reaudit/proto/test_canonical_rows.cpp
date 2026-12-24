// R8.1b CPU illustration (not a Metal proof): which source-level expression changes move bits.
// Build: g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -o /tmp/canon test_canonical_rows.cpp && /tmp/canon
// Model of Metal ops used here (assumption, stated): dot(a,b) = (a0*b0 + a1*b1) + (a2*b2 + a3*b3) without contraction;
// fma() is a true fused multiply-add; "acc += s*(e)" is mul then add (no contraction), as in the non-full / grouped branches.
// What it shows: (1) rows-per-lane register blocking (RB2 -> RB4) keeps every (row,t) expression and is bit-identical;
// (2) T1 stage-2 scalar chain vs grouped dot+dot differ; a grouped kernel that reuses the T1 expression is identical;
// (3) fma(d, X, acc) (full path) vs acc += d*X (non-full generic path) differ; (4) different attention split counts differ.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float dot4(const float* a, const float* b) { return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]); }
static float chain8(const float* w, const float* x) {   // nc_dot2_t / nc_dot1_t inner: w0*a.x + w1*a.y + ... + w7*b.w
    float s = w[0] * x[0];
    for (int i = 1; i < 8; ++i) s = s + w[i] * x[i];
    return s;
}
static float simd_sum32(const float* v) {                // fixed butterfly order (a model of simd_sum)
    float t[32]; std::memcpy(t, v, sizeof t);
    for (int w = 16; w >= 1; w >>= 1) for (int i = 0; i < w; ++i) t[i] = t[i] + t[i + w];
    return t[0];
}
static bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

int main() {
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const int K = 3072, NSB = K / 256, ROWS = 64, T = 8;
    std::vector<float> W(size_t(ROWS) * K), D(size_t(ROWS) * NSB * 8), X(size_t(T) * K);
    for (auto& v : W) v = float(int(U(rng) * 127));          // int8 grid values
    for (auto& v : D) v = U(rng) * 0.01f;
    for (auto& v : X) v = U(rng);
    int fails = 0;

    // Q8 full path, one row r, row t: lane = (ib<<2)|l covers 8 weights per 256-superblock (nc_gemv_q8_0 mapping)
    auto row_full = [&](int r, int t) {
        float lane_acc[32] = {};
        for (int sb = 0; sb < NSB; ++sb)
            for (int lane = 0; lane < 32; ++lane) {
                const int ib = lane >> 2, l = lane & 3, k0 = sb * 256 + ib * 32 + l * 8, xo = sb * 256 + lane * 8;
                const float d = D[(size_t(r) * NSB + sb) * 8 + ib];
                const float* w = &W[size_t(r) * K + k0]; const float* x = &X[size_t(t) * K + xo];
                lane_acc[lane] = std::fma(d, dot4(w, x) + dot4(w + 4, x + 4), lane_acc[lane]);
            }
        return simd_sum32(lane_acc);
    };
    // the same, but the lane loop processes R rows per lane (register blocking): per (row,t) expression unchanged
    auto rows_blocked = [&](int r0, int R, int t, float* out) {
        std::vector<float> acc(size_t(R) * 32, 0.f);
        for (int sb = 0; sb < NSB; ++sb)
            for (int lane = 0; lane < 32; ++lane) {
                const int ib = lane >> 2, l = lane & 3, k0 = sb * 256 + ib * 32 + l * 8, xo = sb * 256 + lane * 8;
                const float* x = &X[size_t(t) * K + xo];          // one x load serves R rows
                for (int q = 0; q < R; ++q) {
                    const int r = r0 + q; const float d = D[(size_t(r) * NSB + sb) * 8 + ib];
                    const float* w = &W[size_t(r) * K + k0];
                    acc[size_t(q) * 32 + lane] = std::fma(d, dot4(w, x) + dot4(w + 4, x + 4), acc[size_t(q) * 32 + lane]);
                }
            }
        for (int q = 0; q < R; ++q) out[q] = simd_sum32(&acc[size_t(q) * 32]);
    };
    // non-full generic branch: acc += s * (dot + dot)
    auto row_nonfull = [&](int r, int t) {
        float lane_acc[32] = {};
        for (int sb = 0; sb < NSB; ++sb)
            for (int lane = 0; lane < 32; ++lane) {
                const int ib = lane >> 2, l = lane & 3, k0 = sb * 256 + ib * 32 + l * 8, xo = sb * 256 + lane * 8;
                const float d = D[(size_t(r) * NSB + sb) * 8 + ib];
                const float* w = &W[size_t(r) * K + k0]; const float* x = &X[size_t(t) * K + xo];
                const float e = dot4(w, x) + dot4(w + 4, x + 4);
                lane_acc[lane] = lane_acc[lane] + d * e;
            }
        return simd_sum32(lane_acc);
    };
    int rb_same = 0, rb_n = 0, nf_diff = 0, nf_n = 0;
    for (int t = 0; t < T; ++t)
        for (int r0 = 0; r0 < ROWS; r0 += 4) {
            float b4[4]; rows_blocked(r0, 4, t, b4);
            for (int q = 0; q < 4; ++q) { rb_same += same(b4[q], row_full(r0 + q, t)); ++rb_n; nf_diff += !same(row_nonfull(r0 + q, t), row_full(r0 + q, t)); ++nf_n; }
        }
    if (rb_same != rb_n) ++fails;
    std::printf("1 RB4 register blocking vs RB2/full path: %d/%d rows bit-identical\n", rb_same, rb_n);
    std::printf("3 non-full generic branch (acc += d*X) vs full path fma(d, X, acc): %d/%d rows differ\n", nf_diff, nf_n);

    // routed stage 2 (K = 4096): T1 = nc_dot2_t scalar chain; grouped = nc_dot2_multi_k dot+dot; canonical grouped = chain
    const int K2 = 4096, NSB2 = K2 / 256; int g_diff = 0, c_same = 0, n2 = 0;
    std::vector<float> W2(K2), S2(NSB2 * 32), X2(size_t(64) * K2);
    for (auto& v : W2) v = float(int(U(rng) * 4));
    for (auto& v : S2) v = U(rng) * 0.05f;
    for (auto& v : X2) v = U(rng);
    for (int c = 0; c < 64; ++c) {
        float t1[32] = {}, gr[32] = {}, cn[32] = {};
        for (int sb = 0; sb < NSB2; ++sb)
            for (int lane = 0; lane < 32; ++lane) {
                const float s = S2[sb * 32 + lane]; const float* w = &W2[sb * 256 + lane * 8]; const float* x = &X2[size_t(c) * K2 + sb * 256 + lane * 8];
                t1[lane] = t1[lane] + s * chain8(w, x);
                gr[lane] = gr[lane] + s * (dot4(w, x) + dot4(w + 4, x + 4));
                cn[lane] = cn[lane] + s * chain8(w, x);           // grouped member, T1 expression reused (weights decoded once)
            }
        const float a = simd_sum32(t1), b = simd_sum32(gr), d = simd_sum32(cn);
        g_diff += !same(a, b); c_same += same(a, d); ++n2;
    }
    if (c_same != n2) ++fails;
    std::printf("2 routed stage2: grouped dot+dot differs from T1 chain in %d/%d members; T1-canonical grouped identical %d/%d\n", g_diff, n2, c_same, n2);

    // attention merge with different split counts (online-softmax partials merged in split order)
    int a_diff = 0;
    for (int it = 0; it < 200; ++it) {
        const int n = 64 + int(rng() % 1984);
        std::vector<float> sc(n), v(n); for (int i = 0; i < n; ++i) { sc[i] = U(rng) * 8; v[i] = U(rng); }
        auto run = [&](int ns) {
            std::vector<float> m(ns, -INFINITY), l(ns, 0.f), a(ns, 0.f);
            for (int s = 0; s < ns; ++s) {
                const int lo = s * n / ns, hi = (s + 1) * n / ns;
                for (int i = lo; i < hi; ++i) m[s] = std::max(m[s], sc[i]);
                for (int i = lo; i < hi; ++i) { const float e = std::exp(sc[i] - m[s]); l[s] += e; a[s] += e * v[i]; }
            }
            float M = -INFINITY; for (int s = 0; s < ns; ++s) M = std::max(M, m[s]);
            float L = 0, A = 0; for (int s = 0; s < ns; ++s) { const float f = std::exp(m[s] - M); L += l[s] * f; A += a[s] * f; }
            return A / L;
        };
        a_diff += !same(run(32), run(16));
    }
    std::printf("4 attention nsplit 32 (T1) vs 16 (T>=2): %d/200 outputs differ\n", a_diff);
    std::printf("%s (%d failures; items 2-4 differences are the point, item 1 must be 0 differences)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
