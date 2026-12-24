#!/usr/bin/env python3
"""R2: Pixtral vision encoder latency model for the current Nano code and for candidate GPU designs.

THEORY ONLY. Inputs are source geometry (nc_pixtral_source.hpp, nc_mmproj_common.hpp:79-89) and stated
assumptions; the only measured numbers are the user's 2026-12-24 encode times, used as a check.
  python3 nano_vision_model.py [--fp32-tflops 14] [--fp16-tflops 50] [--bw 614] [--eff 0.7]
"""
import argparse, math

L, D, F, HEADS, HD = 30, 2048, 6144, 16, 128

def geom(w, h, image_size=1540, unit=28):
    r = max(1.0, max(w, h) / image_size)
    al = lambda n: (max(1, int(round(n / r))) + unit - 1) // unit * unit
    W, H = al(w), al(h)
    return W, H, (W // 14) * (H // 14), (W // 28) * (H // 28)

def flops(N, M):
    lin = 2 * N * L * (4 * D * D + 3 * D * F) + 2 * N * 588 * D + 2 * M * (8192 * D + D * 3072 + 3072 * 3072)
    att = L * HEADS * 2 * 2 * N * N * HD
    return lin, att

def weight_bytes():
    return 2 * (L * (4 * D * D + 3 * D * F) + D * 3072 + 3072 * 3072) + 4 * (588 * D + 8192 * D)

def act_bytes(N):
    # per layer: read x, write/read z, q,k,v, attn out, gate/up, ff, residuals (fp32)
    return L * 4 * N * (D * 10 + F * 4)

def designs(N, M, a):
    lin, att = flops(N, M)
    wb = weight_bytes()
    bw = a.bw * 1e9 * a.eff
    f32 = a.fp32_tflops * 1e12
    f16 = a.fp16_tflops * 1e12
    out = {}
    # current code (R0 fit): 2.5 ns/exp, 1 ns/expanded weight, 0.12 ms/sync, fp32 GPU
    exp = L * HEADS * N * N + L * N * F
    cb_cur = (L * 176 + 80) + L * HEADS * math.ceil(N / 128) * 2
    out['current'] = (exp * 2.5e-9 + 1.65e9 * 1e-9 + cb_cur * 0.12e-3 + (lin + att) / f32, cb_cur)
    # R1 (Xiaodou): GPU softmax, attention in one CB per block; linear unchanged
    cb_r1 = (L * 176 + 80) + L
    out['R1 V1 only'] = (L * N * F * 2.5e-9 + 1.65e9 * 1e-9 + cb_r1 * 0.12e-3 + (lin + att) / f32, cb_r1)
    # R2-A: everything on GPU, fp32 MPS GEMM + GPU softmax, one CB per block (31 CBs)
    t_a = max((lin + att) / f32, (wb * 2 + act_bytes(N)) / bw) + 31 * 0.12e-3
    out['R2-A fp32 MPS, GPU resident'] = (t_a, 31)
    # R2-B: fp32 fused flash attention (MLX steel_attention float32 D=128 style) - no score matrix traffic
    t_b = max((lin + att) / f32, (wb * 2 + act_bytes(N) * 0.8) / bw) + 31 * 0.12e-3
    out['R2-B fp32 + fused attention'] = (t_b, 31)
    # R2-C (U-PR-2, precision change): fp16/bf16 matrix units (NAX) for GEMM and attention
    t_c = max((lin + att) / f16, (wb + act_bytes(N) * 0.5) / bw) + 31 * 0.12e-3
    out['R2-C fp16/bf16 matrix units (gate)'] = (t_c, 31)
    return out, lin, att, wb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fp32-tflops', type=float, default=14.0, help='assumed sustained FP32 GEMM TFLOPS (NOT measured)')
    ap.add_argument('--fp16-tflops', type=float, default=50.0, help='assumed sustained FP16/BF16 matrix-unit TFLOPS (NOT measured)')
    ap.add_argument('--bw', type=float, default=614.0, help='peak GB/s (Apple spec, M5 Max 40-core GPU)')
    ap.add_argument('--eff', type=float, default=0.7, help='achievable fraction of peak bandwidth')
    a = ap.parse_args()
    meas = {(448, 448): 4.862, (1024, 1024): 48.201, (560, 700): 114.293}
    print(f'assumptions: fp32 {a.fp32_tflops} TFLOPS, fp16 {a.fp16_tflops} TFLOPS, {a.bw} GB/s x {a.eff}  (theory)')
    print(f'vision weights {weight_bytes()/1e9:.2f} GB (BF16 blocks + F32 patch/merger)')
    for wh in ((448, 448), (560, 700), (1024, 1024), (1540, 1540)):
        W, H, N, M = geom(*wh)
        out, lin, att, wb = designs(N, M, a)
        m = meas.get(wh)
        print(f'\n{wh[0]}x{wh[1]} -> {W}x{H}, N={N}, M={M}, linear {lin/1e12:.1f} TFLOP, attention {att/1e12:.1f} TFLOP'
              + (f', measured {m} s' if m else ''))
        for k, (t, cb) in out.items():
            print(f'  {k:<36} {t:8.2f} s   syncs {cb:>6}')
        sc = 128 * N * 4
        print(f'  scores tile 128xN fp32 = {sc/1e6:.1f} MB; full NxN per head = {N*N*4/1e6:.0f} MB (do not materialize)')

if __name__ == '__main__':
    main()
