#!/usr/bin/env python3
"""Nano Metal R5 - whole-engine roofline, M5 Max 128 GB vs M5 Ultra 256 GB (MODEL ONLY).

t_forward = bytes / BW_eff + n_dispatch * delta   (+ host E+W per synchronous CB)
delta (GPU cost per dependent dispatch in one serial encoder) is unknown; it is swept and BW_eff is
re-fitted so that plain decode stays at the measured 81.12 tok/s on M5 Max. Ultra numbers assume the
same fitted per-dispatch cost and an inter-die bandwidth scaling factor eta (to measure).
Spec bandwidth: M5 Max 614 GB/s (support.apple.com/128107), M5 Ultra 1.2 TB/s (press, 2026-08-25).
Measured anchors: plain 81.12, DMTP5 k1 107.7 tok/s, prefill 1931 tok/s @32K (repo evidence docs).

  python3 nano_roofline.py [--check]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nano_perf_ledger as L
import nano_multislot_model as MS

GB = 1e9
MAX_SPEC, ULTRA_SPEC = 614 * GB, 1200 * GB
F_MS = 1000 / L.PLAIN_TOKS
ROUND_MS = 14.64             # measured DMTP5 k1 round on M5 Max

def fit(delta_us):
    b = L.decode_bytes(1, 4096)['total']
    n = L.dispatches(1, 4096, False)
    t_bw = F_MS / 1e3 - n * delta_us * 1e-6
    return b / t_bw            # BW_eff on M5 Max

def fwd(rows, ctx, bw, delta_us, c_tflops, spec=False):
    MS.BW = bw
    t, byts, tb, tf = MS.forward_time(rows, [ctx] * rows, c_tflops)
    n = L.dispatches(min(rows, 2) if spec else 1, ctx, spec)
    return t + n * delta_us * 1e-6

def residual_ms(delta_us, c_tflops=8):
    """Round time not explained by the T=2 verify forward on M5 Max: draft (MTP + draft head) plus host
    encode/commit/wait of the synchronous round. Kept fixed on Ultra (conservative)."""
    return ROUND_MS - fwd(2, 4096, fit(delta_us), delta_us, c_tflops, spec=True) * 1e3

def machine_rates(bw, delta_us, c_tflops, ctx=4096):
    out = {}
    res = residual_ms(delta_us) / 1e3
    plain1 = 1 / fwd(1, ctx, bw, delta_us, c_tflops)
    spec1 = (1 + L.ALPHA_PROD) / (fwd(2, ctx, bw, delta_us, c_tflops, spec=True) + res)
    out['plain_1'] = plain1
    out['spec_1'] = spec1
    for S in (2, 4):
        out[f'plain_{S}_today'] = plain1                       # time-shared GPU, no shared reads
        out[f'spec_{S}_today'] = spec1
        out[f'plain_{S}_batched'] = S / fwd(S, ctx, bw, delta_us, c_tflops)
        vb = fwd(2 * S, ctx, bw, delta_us, c_tflops, spec=True)
        out[f'spec_{S}_batched'] = S * (1 + L.ALPHA_PROD) / (vb + res * (1 + 0.15 * (S - 1)))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    print('# R5 roofline (MODEL). plain anchor 81.12 tok/s, DMTP5 k1 anchor 107.7 tok/s on M5 Max')
    print('\n# A. split of the measured 12.33 ms plain step for assumed per-dispatch cost delta')
    n = L.dispatches(1, 4096, False)
    for d in (0, 2, 4):
        bw = fit(d)
        print(f'delta {d} us: dispatch part {n*d/1e3:5.2f} ms, bandwidth part {F_MS-n*d/1e3:5.2f} ms -> BW_eff {bw/GB:5.0f} GB/s ({100*bw/MAX_SPEC:4.1f}% of 614)')
    print('residual (draft + host sync) per round: ' + ', '.join(f'delta {d} us {residual_ms(d):.2f} ms' for d in (0, 2, 4)))
    print('\n# B. tok/s (aggregate) by machine; C = effective GEMV compute for multi-row batches (TFLOPS)')
    hdr = ['plain_1', 'spec_1', 'plain_2_today', 'plain_2_batched', 'plain_4_today', 'plain_4_batched', 'spec_4_today', 'spec_4_batched']
    print('machine / delta / eta / C        ' + ' '.join(f'{h:>15}' for h in hdr))
    results = {}
    for name, spec_bw, cmul in (('M5 Max 128GB', MAX_SPEC, 1.0), ('M5 Ultra 256GB', ULTRA_SPEC, 2.0)):
        for d in (2, 4):
            for eta in ((1.0,) if spec_bw == MAX_SPEC else (0.7, 1.0)):
                for c in (4, 8):
                    bw_max = fit(d)
                    bw = bw_max * (spec_bw / MAX_SPEC) * eta
                    r = machine_rates(bw, d, c * cmul)
                    results[(name, d, eta, c)] = r
                    print(f'{name:14s} d={d} eta={eta:.1f} C={c*cmul:>4.0f} ' + ' '.join(f'{r[h]:15.1f}' for h in hdr))
    print('\n# C. long context (256K every row), M5 Max d=4 C=4 vs Ultra d=4 eta=1 C=8')
    for name, bw, c in (('M5 Max', fit(4), 4), ('M5 Ultra', fit(4) * 2, 8)):
        r = machine_rates(bw, 4, c, ctx=262144)
        print(f'{name:8s}: plain_1 {r["plain_1"]:6.1f}  spec_1 {r["spec_1"]:6.1f}  plain_4_batched {r["plain_4_batched"]:6.1f}  spec_4_batched {r["spec_4_batched"]:6.1f}')
    print('\n# D. prefill (compute-bound, FP16 MPS GEMM path nc_engine.mm 1358-1394)')
    fl = MS.flops_per_row() - 2 * L.VOCAB * L.D      # no LM head per prefill token
    for n_tok, s in L.PREFILL[:1]:
        eff = n_tok / s * fl / 1e12
        print(f'measured {n_tok/s:.0f} tok/s @32K -> {eff:.1f} TFLOPS effective (above the 14 TFLOPS FP32 SIMD peak assumed in R2 -> matrix units very likely in use; inference)')
        print(f'M5 Ultra at 2x compute and same efficiency: ~{2*n_tok/s:.0f} tok/s @32K (MODEL, short-context linear part only)')
    print('\n# E. memory (GiB), Q4 KV, 256K per slot; anchors: 4 slots = 59.08 GiB device (repo evidence)')
    shared, per_slot_decode, per_slot_prefill = 59.08 - 4 * 4.4265, 4.4265 - 3.15, 3.15
    for slots, ram, pw in ((4, 128, 0), (4, 128, 1), (8, 256, 1), (8, 256, 2)):
        tot = shared + slots * per_slot_decode + (slots * per_slot_prefill if pw == 0 else pw * per_slot_prefill)
        print(f'{slots} slots on {ram} GB, prefill workspaces {"per slot" if pw == 0 else pw}: {tot:6.2f} GiB device')
    ok = True
    r = results[('M5 Max 128GB', 4, 1.0, 4)]
    ok &= abs(r['plain_1'] - L.PLAIN_TOKS) < 0.5
    ok &= abs(r['spec_1'] - L.SPEC_TOKS_PROD) < 0.5
    ok &= results[('M5 Ultra 256GB', 4, 1.0, 8)]['plain_1'] < 2 * L.PLAIN_TOKS     # dispatch cost does not scale
    print('\nmodel check:', 'PASS' if ok else 'FAIL')
    if a.check and not ok: sys.exit(1)

if __name__ == '__main__':
    main()
