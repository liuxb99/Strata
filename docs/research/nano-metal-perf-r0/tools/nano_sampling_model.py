#!/usr/bin/env python3
"""Nano Metal R4 - sampled decode / sampled DMTP5 time model (MODEL ONLY, no GPU).

Anchors: plain greedy 81.12 tok/s pipelined (forward 12.33 ms), DMTP5 k1 round 14.64 ms (greedy).
Host costs below are ASSUMPTIONS to be replaced by the R4 A/B measurements (S0-S3):
  E  encode of one forward (~396 dispatches), W completion-to-host latency, S sampler host time.
The x86 Linux timing of the shipped sampler (proto/test_nc_sample_exact) was 1.9 ms full scan vs
0.10 ms on GPU-filtered candidates; an M5 P-core is assumed ~2x faster (to measure).

  python3 nano_sampling_model.py [--check]
"""
import argparse, sys
F = 1000 / 81.12          # ms, one pipelined forward (GPU time per step)
ROUND = 14.64             # ms, greedy DMTP5 k1 round (synchronous)
E, W = 0.5, 0.15          # ms, assumed
S_FULL, S_CAND, S_GPU = 1.0, 0.05, 0.02   # ms on M5 (assumed): full scan, candidates, GPU filter kernels

def plain_sampled_today():   # nc_engine.mm 4430-4446: run() = encode + commit + wait, then CPU sample_token
    return 1000 / (E + F + W + S_FULL)
def plain_sampled_filter_sync():
    return 1000 / (E + F + S_GPU + W + S_CAND)
def plain_sampled_event_pipelined():  # next CB pre-committed, waits on MTLSharedEvent the host signals
    return 1000 / (F + S_GPU + W + S_CAND + 0.02)
def spec_sampled(alpha, round_ms=ROUND, rows=2):
    host = rows * S_CAND + S_GPU * rows       # rows sampled on candidates (row 1 only if row 0 matched)
    return 1000 * (1 + alpha) / (round_ms + host)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    print('# R4 sampled decode model (MODEL; E=%.2f W=%.2f S_full=%.2f S_cand=%.2f ms assumed)' % (E, W, S_FULL, S_CAND))
    print(f'plain greedy (measured anchor)            : {1000/F:6.1f} tok/s')
    print(f'plain sampled today (sync, full scan)     : {plain_sampled_today():6.1f} tok/s')
    print(f'plain sampled, GPU filter, still sync     : {plain_sampled_filter_sync():6.1f} tok/s')
    print(f'plain sampled, GPU filter + event pipeline: {plain_sampled_event_pipelined():6.1f} tok/s')
    print('\n# TDSM DMTP5 k1: alpha_T = E[p_T(draft)] (to measure, R4-X1); greedy alpha 0.577')
    for al in (0.30, 0.40, 0.50, 0.577):
        print(f'alpha_T {al:5.3f}: {spec_sampled(al):6.1f} tok/s   (round -0.8 ms pipelined: {spec_sampled(al, ROUND-0.8):6.1f})')
    be = (ROUND + 4 * S_CAND) / (1000 / plain_sampled_event_pipelined()) - 1
    print(f'\nbreak-even alpha_T vs pipelined plain sampled: {be:.3f}')
    ok = abs(spec_sampled(0.577, rows=0) - 107.7) < 0.5 and plain_sampled_today() < 1000 / F
    print('model check:', 'PASS' if ok else 'FAIL')
    if a.check and not ok: sys.exit(1)

if __name__ == '__main__':
    main()
