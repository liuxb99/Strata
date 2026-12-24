#!/usr/bin/env python3
"""R7 cross-slot throughput ledger (MODEL calibrated on archived REAL measurements).

Every input constant below is copied from an archived measurement in liuxb99/strata:
  X0  = research/nano-r3-x0-forward-isolated @efd53ae5  docs/nano-r3/x0-forward/
        (same-slot target forward, 4K ctx, Q4 KV, M5 Max, GPU P50 of 200 reps; stage-profile 1 rep)
  AB  = research/nano-r6-q8-dmtp-serving-verified-20261224 @90385e09  docs/nano-r3/q8-serving-dmtp/
        (4 slots, DMTP5 draft-k1, 4x256 tokens, cohort off/on, trace hashes off)
  TR  = same branch, evidence/native-20261224/{correctness-*,perf-on}/native.trace
Nothing here was run on a Mac. Projections are a model, not a measurement.
Run:  python3 -I xslot_ledger.py [--check]
"""
import sys

# ---------------- archived real inputs ----------------
X0_P50 = {1: 11.689, 2: 13.472, 3: 15.215, 4: 16.897}          # ms, real GPU P50
# stage-profile per-kernel totals (ms, one rep; serialised encoders => sum > P50)
PROF = {
    1: dict(gemv_q8=2.68691, mgemv6=5.70063, moe=0.49479 + 2.83529, route=0.67038, comb=0.30909,
            gdp=0.27288, attn=0.10904 + 0.05804 + 0.09296, wr=0.65722, rms=0.23821, misc=0.00954 + 0.00654 + 0.00542),
    2: dict(gemv_q8=2.73088, mgemv6=5.64512, moe=0.76471 + 4.10946, route=0.79713, comb=0.35363,
            gdp=0.34746, attn=0.06596 + 0.05825 + 0.08421, wr=0.67433, rms=0.23625, misc=0.00842 + 0.00558 + 0.00538),
    3: dict(gemv_q8=2.78967, mgemv6=5.67138, moe=1.01283 + 5.31492, route=0.82946, comb=0.43000,
            gdp=0.44008, attn=0.06558 + 0.06692 + 0.08975, wr=0.65484, rms=0.24775, misc=0.00767 + 0.00504 + 0.00542),
    4: dict(gemv_q8=3.06429, mgemv6=5.75016, moe=1.26838 + 6.37434, route=0.89384, comb=0.52200,
            gdp=0.49629, attn=0.06492 + 0.08254 + 0.07483, wr=0.65703, rms=0.26275, misc=0.00688 + 0.00438 + 0.00579),
}
HEAD_2ROW_SOLO_MS = 1.638      # TR correctness-on, cohort req=1 rows=2, median head_gpu_ms (53 events)
HEAD_4ROW_MS = 1.520           # TR perf-on, req=2 rows=4 (277 events)
ROUND_SOLO_MS = (14.03, 15.14) # TR correctness-off rid1 rounds 1-2, whole DMTP round CB incl. head (only slot active)
AB_WALL_MS = (8325.3685, 7922.685333)
AB_TOKENS = 1024
AB_TTFT_MS = (693.4, 666.2)    # mean of the 4 slots, off / on
HEAD_DISP = (613, 335)         # original / cohort head dispatches (perf arm)
ACCEPTED, DRAFTED = 96, 163    # TR correctness, depth1, identical both arms
HEAD_BYTES = 855638016         # X0_META head_q8_logical_bytes_per_forward
ROUTED_GB_PER_ROW = 0.686      # perf-r0 ledger (IQ3_XXS 3.116 bpw, 10 experts x 28 layers)

def lin(y1, y2, x1, x2, x):
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

def main():
    out = []
    p = lambda *a: out.append(" ".join(str(x) for x in a))
    alpha = ACCEPTED / DRAFTED
    tpr = 1.0 + alpha                                  # tokens per DMTP k1 round per slot
    p("# A. X0 same-slot forward ledger (stage-profile ms scaled to real P50)")
    led = {}
    for T in (1, 2, 3, 4):
        s = sum(PROF[T].values()); k = X0_P50[T] / s
        led[T] = {n: v * k for n, v in PROF[T].items()}
        p("T=%d profile_sum %.3f  real_P50 %.3f  scale %.3f" % (T, s, X0_P50[T], k))
    # split head out of gemv_q8 using the measured head dispatch (2 rows, solo)
    T = 2; L = dict(led[T]); head = HEAD_2ROW_SOLO_MS
    trunk = L['gemv_q8'] - head + L['mgemv6']
    moe = L['moe']; routed_slope = (led[4]['moe'] - led[2]['moe']) / 2.0
    shared_moe = moe - 2 * routed_slope
    rows = [("LM head Q8 (0.856 GB)", head), ("trunk Q8 GEMV", trunk),
            ("MoE fused: shared expert + fixed", shared_moe), ("MoE fused: routed experts (2 rows)", 2 * routed_slope),
            ("router + up_combine", L['route'] + L['comb']), ("GDP step (32 layers)", L['gdp']),
            ("DSA kv_write/attn (8 layers)", L['attn']), ("rmsnorm/residual", L['wr'] + L['rms']), ("embed/argmax", L['misc'])]
    tot = sum(v for _, v in rows)
    p("\n# B. T=2 verify forward per slot, real ms (X0-derived)")
    for n, v in rows: p("  %-38s %6.3f ms  %5.1f%%" % (n, v, 100 * v / tot))
    p("  %-38s %6.3f ms" % ("sum", tot))
    p("  head achieved bandwidth %.0f GB/s; routed expert per row %.3f ms -> %.0f GB/s" %
      (HEAD_BYTES / 1e9 / (head / 1e3), routed_slope, ROUTED_GB_PER_ROW / (routed_slope / 1e3)))
    draft = (ROUND_SOLO_MS[0] + ROUND_SOLO_MS[1]) / 2 - X0_P50[2]
    p("  draft side (flush+restore+MTP+proxy head) ~= solo round %.2f-%.2f - X0 T2 %.2f = %.2f ms (0.6..1.7)" %
      (ROUND_SOLO_MS[0], ROUND_SOLO_MS[1], X0_P50[2], draft))
    draft = max(draft, 0.6)
    per_slot_round = tot + draft
    p("\n# C. today 4 slots, independent queues (calibration on AB baseline)")
    dec_ms = AB_WALL_MS[0] - AB_TTFT_MS[0]
    agg = AB_TOKENS / (dec_ms / 1e3)
    work = 4 * per_slot_round
    wall_round = 4 * tpr / agg * 1e3
    g = work / wall_round
    p("  alpha %.3f tokens/round/slot %.3f; decode-only aggregate %.1f tok/s (end-to-end %.1f)" %
      (alpha, tpr, agg, AB_TOKENS / (AB_WALL_MS[0] / 1e3)))
    p("  GPU work per 4-slot round %.2f ms; wall per 4-slot round %.2f ms -> concurrency gain g=%.2f" % (work, wall_round, g))
    f_head = 4 * head / work
    s_cut = 1 - HEAD_DISP[1] / HEAD_DISP[0]
    sp = 1 / (1 - f_head * s_cut)
    p("\n# D. Amdahl for the Q8 head cohort")
    p("  head share of GPU work f=%.3f; dispatches removed s=%.3f -> predicted speedup %.4f; measured %.4f" %
      (f_head, s_cut, sp, AB_WALL_MS[0] / AB_WALL_MS[1]))
    p("  ceiling with NT4 groups (8 rows -> 2 reads): %.4f ; with an NT8 head (1 read): %.4f ; head deleted: %.4f" %
      (1 / (1 - f_head * 0.5), 1 / (1 - f_head * 0.75), 1 / (1 - f_head)))
    p("  dispatch count is not time: head is 1 of ~425 dispatches/round/slot but %.1f%% of GPU time" % (100 * f_head))
    # ---------------- projections ----------------
    p("\n# E. cross-slot batched verify (R8), 4 slots x 2 rows = 8 rows, MODEL")
    gemv4 = led[4]['gemv_q8'] + led[4]['mgemv6']; gemv2 = led[2]['gemv_q8'] + led[2]['mgemv6']
    gemv8_lin = lin(gemv2, gemv4, 2, 4, 8)
    cases = {
        # name: (head, trunk factor, shared moe factor, routed dedup, moe ovh, router, state, norms, drafts, cpu)
        "optimistic":  (1.60, 1.05, 1.00, 0.15, 0.34, 1.65, 0.80, 0.85, 1.5, 0.3),
        "central":     (1.80, 1.20, 1.10, 0.07, 0.45, 1.80, 1.20, 0.90, 2.0, 0.8),
        "pessimistic": (2.00, 1.35, 1.30, 0.00, 0.60, 2.00, 1.90, 1.00, 4.0, 1.5),
    }
    res = {}
    for n, (h, tf, sf, dd, ov, rt, stt, nm, dr, cpu) in cases.items():
        r = h + trunk * tf + shared_moe * sf + 8 * routed_slope * (1 - dd) + ov + rt + stt + nm + dr + cpu
        res[n] = 4 * tpr / r * 1e3
        p("  %-11s round %.2f ms -> aggregate %.0f tok/s (x%.2f vs today %.0f)" % (n, r, res[n], res[n] / agg, agg))
    p("  (X0 GEMV linear T8 extrapolation %.2f ms vs trunk+head T2 %.2f ms: x%.2f)" % (gemv8_lin, gemv2, gemv8_lin / gemv2))
    by = HEAD_BYTES / 1e9 + 2.97 + 0.75 + 8 * ROUTED_GB_PER_ROW * 0.93 + 0.4
    for bw in (520.0, 560.0):
        p("  bandwidth floor %.2f GB/round at %.0f GB/s -> %.1f ms -> ceiling %.0f tok/s" % (by, bw, by / bw * 1e3, 4 * tpr / (by / bw)))
    p("\n# F. R9 (batched MTP draft + overlapped encode) on top of central")
    c = cases["central"]; r9 = (c[0] + trunk * c[1] + shared_moe * c[2] + 8 * routed_slope * (1 - c[3]) + c[4] + c[5] + c[6] + c[7] + 0.8 + 0.2)
    p("  round %.2f ms -> %.0f tok/s" % (r9, 4 * tpr / r9 * 1e3))
    p("\n# G. long context 4x256K (indexer 0.596 GB per row per forward, perf-r0 ledger), MODEL")
    for nm, gb in (("per-row indexer reads (today's kernel shape)", 8 * 0.596), ("one indexer read per slot (multi-query scores)", 4 * 0.596)):
        rr = (c[0] + trunk * c[1] + shared_moe * c[2] + 8 * routed_slope * (1 - c[3]) + c[4] + c[5] + c[6] + c[7] + c[8] + c[9]) + gb / 560 * 1e3
        p("  %-48s +%.2f GB -> round %.2f ms -> %.0f tok/s" % (nm, gb, rr, 4 * tpr / rr * 1e3))
    p("\n# H. DMTP depth under batching (bandwidth floor, short ctx, MODEL)")
    for k, chain in ((1, [alpha]), (2, [alpha, 0.5]), (3, [alpha, 0.5, 0.45])):
        toks = 1.0; pr = 1.0
        for a in chain: pr *= a; toks += pr
        rws = 4 * (k + 1); gb = HEAD_BYTES / 1e9 + 2.97 + 0.75 + rws * ROUTED_GB_PER_ROW * 0.93 + 0.4
        p("  k=%d rows %2d tokens/round %.2f bytes %.2f GB -> floor %.0f tok/s" % (k, rws, 4 * toks, gb, 4 * toks / (gb / 560)))
    if "--check" in sys.argv:
        ok = abs(sp - AB_WALL_MS[0] / AB_WALL_MS[1]) < 0.01 and 1.15 < g < 1.35 and 190 < res["pessimistic"] and res["central"] < 300
        p("\nmodel check:", "PASS" if ok else "FAIL")
        if not ok: print("\n".join(out)); sys.exit(1)
    print("\n".join(out))

if __name__ == "__main__":
    main()
