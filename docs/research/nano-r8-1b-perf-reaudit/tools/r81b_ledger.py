#!/usr/bin/env python3
"""R8.1b time / bandwidth ledger rebuilt on REAL measurements.

Inputs (all labelled):
  MEASURED  R8-0 stage-profile per-kernel totals T1..T8 (legacy routes), parsed from
            docs/research/nano-r8-0-forward-measured/evidence/stage-profile/stdout.log (this branch).
  MEASURED  GPU P50 T1..T8, legacy and NT8 candidate (user report, evidence/USER-REPORTED-R8-1.txt).
  MEASURED  D0 tiny dependent dispatch slope 1.33..3.58 us (research/nano-r5-x0-dispatch-20261224).
  MEASURED  TR: alpha 96/163, draft-side ~1.1 ms/round/slot, today 134 tok/s decode-only (R7 ledger).
  DERIVED   logical weight bytes per kernel family from tensor shapes in nc_engine.mm (Q8_0 = 34 B / 32).
  DERIVED   profile instrumentation overhead per call = (kernel-counter sum - profiled CB) / calls.
  MODEL     everything under "projection".
Nothing here was run on a Mac.  python3 -I r81b_ledger.py [--check]
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_LOG = os.path.join(HERE, "../../nano-r8-0-forward-measured/evidence/stage-profile/stdout.log")
PROFILE_CB = {1: 11.608, 2: 13.311, 3: 15.072, 4: 16.654, 5: 25.170, 6: 29.052, 7: 33.440, 8: 31.583}  # R8-0 README, profiled CB ms
OLD = [11.631, 13.400, 15.122, 16.800, 27.074, 31.559, 36.103, 34.283]
NT8 = [12.440, 14.470, 16.861, 19.379, 22.295, 25.223, 28.034, 30.876]

Q8 = 34.0 / 32.0
GB = 1e9
# logical bytes per forward (DERIVED from shapes; see 01_LEDGER section 2)
B = {
    "gdp_in":   32 * 18528 * 3072 * Q8,
    "gdp_wo":   32 * 3072 * 1536 * Q8,
    "dsa_qkv":  8 * 4736 * 3072 * Q8,
    "dsa_wo":   8 * 3072 * 4096 * Q8,
    "moe_gd":   28 * 1280 * 3072 * Q8,
    "moe_up":   28 * 3072 * 768 * Q8,
    "shared":   28 * 2 * 4096 * 3072 * Q8,
    "dense":    4 * 2 * 12288 * 3072 * Q8,
    "head":     262144 * 3072 * Q8,
}
ROUTED_ROW = (24 * 10 * 2 * 4096 * 768 * 3.0625 + 4 * 10 * 2 * 4096 * 768 * 3.4375) / 8  # IQ3_XXS x24 layers, IQ3_S x4
FAM_BYTES = {
    "multi_gemv6": B["gdp_in"] + B["dsa_qkv"] + B["moe_gd"],
    "gemv_q8 (gdp/dsa wo, dense, head)": B["gdp_wo"] + B["dsa_wo"] + B["dense"] + B["head"],
    "shared expert": B["shared"],
    "up_combine": B["moe_up"],
}
SMALL = ("nc_route2_norot", "nc_route2_dedup", "nc_up_combine", "nc_gdp_step", "nc_dsa_attn_merge", "nc_q4_dsa_attn_part",
         "nc_q4_dsa_kv_write", "nc_read_rms2", "nc_write_read", "nc_embed", "nc_argmax1", "nc_argmax2")

def parse(path):
    prof = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"X0_KERNEL t=(\d+) name=(\S+) calls=(\d+) total_ms=([\d.]+)", line)
        if m:
            prof.setdefault(int(m[1]), {})[m[2]] = (int(m[3]), float(m[4]))
    return prof

def main():
    out = []; p = lambda *a: out.append(" ".join(str(x) for x in a))
    prof = parse(PROFILE_LOG)
    alpha = 96 / 163; tpr = 1 + alpha
    p("# A. measured totals (GPU P50 ms) and per-row increments")
    p("T      old     NT8   NT8-old   d_old   d_NT8")
    for t in range(8):
        do = OLD[t] - OLD[t - 1] if t else 0; dn = NT8[t] - NT8[t - 1] if t else 0
        p("%d  %7.3f %7.3f %+7.3f %7.3f %7.3f" % (t + 1, OLD[t], NT8[t], NT8[t] - OLD[t], do, dn))
    s_old = (OLD[3] - OLD[0]) / 3; s_lo = (NT8[3] - NT8[0]) / 3; s_hi = (NT8[7] - NT8[3]) / 4
    p("slope ms/row: old fused T1-4 %.3f | NT8 T1-4 %.3f | NT8 T4-8 %.3f" % (s_old, s_lo, s_hi))

    p("\n# B. legacy stage-profile families (R8-0, MEASURED; overhead-corrected = DERIVED)")
    ov = {}
    for t in range(1, 9):
        tot = sum(v[1] for v in prof[t].values()); calls = sum(v[0] for v in prof[t].values())
        ov[t] = (tot - PROFILE_CB[t]) / calls
    p("instrumentation overhead us/call: " + " ".join("T%d=%.1f" % (t, ov[t] * 1e3) for t in range(1, 9)))
    o = ov[1]  # T1..T4 serial; use the T1 value as the per-call correction (assumption, stated)
    def fam(t, names):
        c = sum(prof[t][n][0] for n in names if n in prof[t]); ms = sum(prof[t][n][1] for n in names if n in prof[t])
        return ms, c, ms - c * o
    rows = []
    for t in range(1, 9):
        nt = 1 if t == 1 else t if t <= 4 else 8
        mg = fam(t, ["nc_multi_gemv6_gguf_%d" % nt])
        gq = fam(t, ["nc_gemv_q8_0_%d" % t] if t <= 4 else ["nc_gemv_gguf_8", "nc_gemv_act_gguf_8"])
        moe = fam(t, [n for n in prof[t] if n.startswith("nc_moe_fused") or n in ("nc_expert_gemv_iq", "nc_expert_act", "nc_relu2")])
        sm = fam(t, [n for n in prof[t] if n in SMALL])
        rows.append((t, mg, gq, moe, sm))
        p("T%d multi_gemv6 %6.2f  gemv(q8|gguf8) %6.2f  MoE(+shared) %6.2f  small %5.2f   [corrected ms]" %
          (t, mg[2], gq[2], moe[2], sm[2]))
    p("\n# C. achieved logical bandwidth / compute (DERIVED from B)")
    mg1, mg4, mg8 = rows[0][1][2], rows[3][1][2], rows[7][1][2]
    gq1 = rows[0][2][2]
    bw = lambda b, ms: b / GB / (ms / 1e3)
    p("multi_gemv6 (%.3f GB): T1 %.0f GB/s, T4 %.0f GB/s, T8 %.0f GB/s logical" %
      (FAM_BYTES["multi_gemv6"] / GB, bw(FAM_BYTES["multi_gemv6"], mg1), bw(FAM_BYTES["multi_gemv6"], mg4), bw(FAM_BYTES["multi_gemv6"], mg8)))
    p("gemv_q8_0 family (%.3f GB): T1 %.0f GB/s" % (FAM_BYTES["gemv_q8 (gdp/dsa wo, dense, head)"] / GB, bw(FAM_BYTES["gemv_q8 (gdp/dsa wo, dense, head)"], gq1)))
    fl8 = 2 * FAM_BYTES["multi_gemv6"] / Q8 * 8
    p("multi_gemv6 NT8 at 8 rows: %.1f GFLOP in %.2f ms = %.2f TFLOPS effective (compute/L1 knee)" % (fl8 / 1e9, mg8, fl8 / mg8 / 1e9))
    gemv8 = rows[7][1][2] + rows[7][2][2]
    gemv8_bytes = FAM_BYTES["multi_gemv6"] + FAM_BYTES["gemv_q8 (gdp/dsa wo, dense, head)"] + FAM_BYTES["shared expert"]
    p("legacy T8 GEMV families (multi + gguf8 incl. shared) %.2f ms for %.3f GB -> %.0f GB/s" % (gemv8, gemv8_bytes / GB, bw(gemv8_bytes, gemv8)))
    moe1 = rows[0][3][2]
    p("fused MoE T1 (shared %.3f + routed %.3f GB) %.2f ms -> %.0f GB/s" % (B["shared"] / GB, ROUTED_ROW / GB, moe1, bw(B["shared"] + ROUTED_ROW, moe1)))
    routed_slope = (rows[3][3][2] - rows[0][3][2]) / 3
    p("routed slope (fused dedup T1->T4): %.3f ms/row (profile-corrected) -> %.0f GB/s" % (routed_slope, bw(ROUTED_ROW, routed_slope)))

    p("\n# D. why T8 = 30.876 ms (NT8 candidate) -- decomposition")
    ms = lambda b, gbps: b / GB / gbps * 1e3
    all_bytes = sum(FAM_BYTES.values()); distinct = 0.934  # uniform-routing distinct fraction at 8 rows (R7 model)
    routed8 = 8 * ROUTED_ROW * distinct
    for bwv in (550.0, 580.0):
        p("bytes floor at %.0f GB/s: GEMV-class %.3f GB -> %.2f ms, routed(8 rows, U~74.7) %.3f GB -> %.2f ms" %
          (bwv, all_bytes / GB, ms(all_bytes, bwv), routed8 / GB, ms(routed8, bwv)))
    small8 = rows[7][4][2]
    p("small kernels T8 (legacy, corrected) %.2f ms; dispatch dependency (D0 1.33-3.58 us x ~370) 0.49-1.32 ms" % small8)
    h1 = s_hi - routed_slope - 0.09
    p("NT8 rows 5..8 slope %.3f = routed %.3f + small ~0.09 + GEMV compute %.3f ms/row (DERIVED)" % (s_hi, routed_slope, h1))
    h2 = NT8[3] - OLD[3]
    p("NT8 T1 penalty +%.2f ms and T4 +%.2f ms vs old: width-dependent, consistent with the non-full generic branch (H2)" % (NT8[0] - OLD[0], h2))
    floor = ms(all_bytes, 580.0) + ms(routed8, 550.0) + small8
    p("floor-type sum: GEMV-class@580 %.2f + routed@550 %.2f + small %.2f = %.2f ms; measured 30.876 -> excess %.2f ms" %
      (ms(all_bytes, 580.0), ms(routed8, 550.0), small8, floor, 30.876 - floor))
    h1t = 4 * h1
    rest = 30.876 - floor - h1t - h2
    p("excess split: H1 GEMV compute beyond 4 rows ~%.2f ms, H2 width penalty carried from T4 ~%.2f ms, rest %.2f ms (H3/H5, needs NT8 profile)" %
      (h1t, h2, rest))

    p("\n# E. projection (MODEL): T8 after each kernel stage")
    k0 = 30.876 - 0.8 * h2
    k1 = (k0 - h1t, k0 - 0.5 * h1t)
    k2 = (k1[0] - 0.8 * max(rest, 0), k1[1] - 0.3 * max(rest, 0))
    k3 = (k2[0] - 0.5, k2[1] - 0.2)
    for n, (lo, hi) in (("today NT8", (30.876, 30.876)), ("K0 exact-width full-path templates (H2)", (k0, k0)),
                        ("K0+K1 register-blocked RB4 Q8 GEMV (H1 removed..halved)", k1),
                        ("K0+K1+K2 lean routed kernel, shared expert split out (rest 80%..30%)", k2),
                        ("+K3 cross-slot parallel GDP/DSA segments", k3)):
        p("  %-70s T8 %.1f..%.1f ms" % (n, min(lo, hi), max(lo, hi)))
    p("  physical floor (bytes @580 / @550 + small 2.0 / %.1f): %.1f..%.1f ms" %
      (small8, ms(all_bytes + routed8, 580.0) + 2.0, ms(all_bytes + routed8, 550.0) + small8))
    p("\n# F. what T8 means for 4-slot DMTP5 k1 throughput (MODEL; alpha %.3f, %.3f tok/round/slot)" % (alpha, tpr))
    for t8 in (30.876, 26.0, 23.0, 21.0):
        r8 = t8 + 4 * 1.1 + 0.8; r9 = t8 + 1.5 + 0.4
        p("  T8 %.1f ms: R8 round %.1f ms -> %.0f tok/s ; with R9 batched draft %.1f ms -> %.0f tok/s" %
          (t8, r8, 4 * tpr / r8 * 1e3, r9, 4 * tpr / r9 * 1e3))
    pair = OLD[3] + 2 * 1.1 + 0.5
    p("  alt A pairs (2 slots x 2 rows = T4, existing verified kernels): pair round %.1f ms, 2 pairs/round -> %.0f tok/s;"
      " with 1.15x queue overlap -> %.0f" % (pair, 4 * tpr / (2 * pair) * 1e3, 1.15 * 4 * tpr / (2 * pair) * 1e3))
    p("  today (independent slots + head cohort): 134 decode-only (AB measured)")
    if "--check" in sys.argv:
        ok = 380 < bw(FAM_BYTES["multi_gemv6"], mg1) < 460 and 2.0 < s_hi < 3.2 and 18 < floor < 22
        p("\nmodel check:", "PASS" if ok else "FAIL")
        print("\n".join(out))
        sys.exit(0 if ok else 1)
    print("\n".join(out))

if __name__ == "__main__":
    main()
