#!/usr/bin/env python3
"""Nano Metal R3 - cross-slot shared-trunk batching model (no GPU, no model).

Builds on nano_perf_ledger.py (same constants, same source revision f32a0c8).
Everything printed here is a MODEL. Measured anchors: plain 81.12 tok/s, DMTP5 k1 107.7 tok/s,
alpha 0.577, 4-way aggregate ~108 tok/s (docs quoted in nano_perf_ledger.py / R0 report).

  python3 nano_multislot_model.py           # tables
  python3 nano_multislot_model.py --check   # self-consistency (exit 1 on failure)
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nano_perf_ledger as L

BW = None   # effective GB/s, calibrated below from plain decode

def calib_bw():
    b = L.decode_bytes(1, 4096)['total']
    return b / (1.0 / L.PLAIN_TOKS)            # bytes per second

def uniq_experts(rows):
    """Expected distinct experts per MoE layer for `rows` rows with independent uniform top-10 routing.
    Real routing is skewed (router bias, topic overlap) -> fewer distinct experts -> this is the
    conservative (more bytes) case. Replace with the measured histogram (A/B X3)."""
    q = 1.0 - L.TOPK / L.NEXP
    return L.NEXP * (1.0 - q ** rows)

def flops_per_row():
    p = L.trunk_params()
    dense = p['gdp'] + p['dsa'] + p['moe_rest'] + p['dense'] + p['head'] + p['moe_gate']
    experts = L.N_MOE * L.TOPK * 2 * L.E_HID * L.E_LAT
    return 2.0 * (dense + experts)

def forward_time(rows, ctx_list, c_eff_tflops, overhead_ms=0.0):
    """One batched forward of `rows` rows (ctx_list: context per row). Roofline max(bytes, flops)."""
    b = L.decode_bytes(1, 0, uniq=uniq_experts(rows))
    trunk = b['trunk'] + (rows - 1) * L.D * L.Q8          # embed rows
    experts = b['experts']
    per_row = 0.0
    for c in ctx_list:
        r = L.decode_bytes(1, c)
        per_row += r['gdp_state'] + r['indexer'] + r['kv']
    byts = trunk + experts + per_row
    t_bw = byts / BW
    t_fl = rows * flops_per_row() / (c_eff_tflops * 1e12)
    return max(t_bw, t_fl) + overhead_ms / 1e3, byts, t_bw, t_fl

DRAFT_MS = 0.70      # R0 ledger C: k1 round 14.64 ms - modelled verify 13.95 ms
def spec_round(slots, ctx, c_eff, alpha=L.ALPHA_PROD, k=1, draft_share=0.15):
    rows = slots * (k + 1)
    t, byts, tb, tf = forward_time(rows, [ctx] * rows, c_eff)
    draft = DRAFT_MS * (1 + draft_share * (slots - 1)) / 1e3   # batched MTP: weights read once (hypothesis)
    toks = slots * (1 + alpha)                                  # k=1 expected tokens per slot per round
    return toks / (t + draft), t + draft

def main():
    global BW
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    BW = calib_bw()
    print('# R3 cross-slot batching model (MODEL ONLY; calibrated on plain 81.12 tok/s)')
    print(f'effective bandwidth {BW/1e9:.0f} GB/s; flops/row {flops_per_row()/1e9:.1f} GFLOP '
          f'(T=1 achieved {flops_per_row()*L.PLAIN_TOKS/1e12:.2f} TFLOPS while bandwidth bound)')
    print('\n# A. distinct experts per MoE layer (independent uniform routing = upper bound)')
    for r in (1, 2, 3, 4, 6, 8):
        print(f'rows {r}: {uniq_experts(r):6.1f} distinct of {r*10} routed  (dedup saves {100*(1-uniq_experts(r)/(r*10)):4.1f}%)')
    print('\n# B. plain decode, S slots x 1 row, ctx 4K, roofline with effective compute C (TFLOPS, to measure)')
    print('S  bytes GB  t_bw ms  ' + '  '.join(f'C={c:>3} agg/slot tok/s' for c in (2, 4, 8)))
    rows_b = {}
    for S in (1, 2, 3, 4):
        cells = []
        for c in (2, 4, 8):
            t, byts, tb, tf = forward_time(S, [4096] * S, c)
            cells.append(f'{S/t:6.1f}/{1/t:5.1f}')
            rows_b[(S, c)] = S / t
        print(f'{S}  {byts/1e9:7.3f}  {tb*1e3:7.2f}  ' + '        '.join(cells))
    print('today (separate queues, no shared reads): aggregate ~ 1-way (measured 4-way 108 vs 1-way 107.7 with DMTP5)')
    print('\n# C. DMTP5 k1 batched: S slots x 2 verify rows + batched drafts (alpha 0.577)')
    print('S  rows  ' + '  '.join(f'C={c:>3} agg/slot tok/s  round ms' for c in (2, 4, 8)))
    rows_c = {}
    for S in (1, 2, 3, 4):
        cells = []
        for c in (2, 4, 8):
            tps, rt = spec_round(S, 4096, c)
            cells.append(f'{tps:6.1f}/{tps/S:5.1f} {rt*1e3:6.2f}')
            rows_c[(S, c)] = tps
        print(f'{S}  {2*S:4d}  ' + '    '.join(cells))
    print('\n# D. ragged contexts, 4 slots plain (C=4): one long row costs the whole batch its indexer bytes')
    for ctxs in ([4096] * 4, [262144, 4096, 4096, 4096], [65536, 32768, 8192, 2048], [262144] * 4):
        t, byts, tb, tf = forward_time(4, ctxs, 4)
        print(f'ctx {ctxs}: {byts/1e9:6.3f} GB  {t*1e3:6.2f} ms  agg {4/t:6.1f} tok/s')
    print('\n# E. crossover: rows where compute time = bandwidth time')
    for c in (2, 4, 8, 14):
        cross = None
        for r in range(1, 33):
            t, byts, tb, tf = forward_time(r, [4096] * r, c)
            if tf >= tb:
                cross = r; break
        print(f'C={c:>2} TFLOPS: compute-bound from {cross} rows' if cross else f'C={c} TFLOPS: bandwidth-bound to 32 rows')
    ok = True
    t1, *_ = forward_time(1, [4096], 8)
    ok &= abs(1 / t1 - L.PLAIN_TOKS) < 0.5                    # calibration reproduces plain
    ok &= abs(uniq_experts(1) - 10) < 1e-9
    tps1, rt1 = spec_round(1, 4096, 8)
    ok &= abs(rt1 * 1e3 - 14.64) < 0.4                         # k1 round reproduces measured 14.64 ms
    ok &= rows_b[(4, 8)] > 2.5 * rows_b[(1, 8)]                # sharing trunk reads must pay off when bw bound
    print('\nmodel check:', 'PASS' if ok else 'FAIL')
    if a.check and not ok: sys.exit(1)

if __name__ == '__main__':
    main()
