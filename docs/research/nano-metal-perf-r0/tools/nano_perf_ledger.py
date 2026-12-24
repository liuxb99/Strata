#!/usr/bin/env python3
"""Nano Metal Performance Audit R0 - static performance ledger (no GPU, no model).

Every constant is read from source at research/nano-r1-weight-zero-copy-20261224 @ f32a0c8
(engine identical to deployed core 96634f1). Measured anchors are quoted from the repo's own
evidence docs. Anything else is a model estimate and is labelled as such in the output.

  python3 nano_perf_ledger.py            # all tables
  python3 nano_perf_ledger.py --check    # model vs measured anchors (exit 1 on large miss)
"""
import argparse, math, sys

GiB = 1 << 30
# ---- model geometry (nc_config.hpp:44-108, nc_engine.mm:1196-1222 alloc_scratch) ----
D, VOCAB = 3072, 262144
N_GDP, N_DSA, N_MOE, N_DENSE = 32, 8, 28, 4          # 40 blocks, 28 MoE (docs/nano-r1), 72 sublayers -> 32 FFN
GDP_PROJ = 18528                                      # q3072 + k9216 + v4608 + gate1536 + decay24 + beta72
GDP_O = 1536
DSA_Q, DSA_KV, DSA_IDXQ, DSA_IDXK, DSA_O = 4096, 256, 512, 128, 4096
E_HID, E_LAT, TOPK, NEXP = 4096, 768, 10, 512
SH_HID, DENSE_HID = 4096, 12288

# ---- byte widths ----
Q8 = 34 / 32            # GGUF Q8_0: 34 B per 32 weights
TRUNK_GIB_MEASURED = 5.07   # docs/nano-r1/02_MAC_NATIVE_IQ3_ACCEPTANCE line 7 ("trunk 5.07 GiB")
EXPERT_GIB_MEASURED = 32.72

def trunk_params():
    g = N_GDP * (GDP_PROJ * D + D * GDP_O)
    a = N_DSA * (DSA_Q * D + 2 * DSA_KV * D + DSA_IDXQ * D + DSA_IDXK * D + 4 * D + D * DSA_O)
    m_gate = N_MOE * NEXP * D                      # router (assumed F32, see check)
    m_rest = N_MOE * (E_LAT * D + D * E_LAT + SH_HID * D + D * SH_HID)
    d = N_DENSE * (DENSE_HID * D * 2)
    emb = VOCAB * D
    head = VOCAB * D
    return dict(gdp=g, dsa=a, moe_gate=m_gate, moe_rest=m_rest, dense=d, emb=emb, head=head)

def trunk_bytes_on_disk():
    p = trunk_params()
    q8 = (p['gdp'] + p['dsa'] + p['moe_rest'] + p['dense'] + p['emb'] + p['head']) * Q8
    f32 = p['moe_gate'] * 4
    return q8 + f32

def expert_bpw():
    params = N_MOE * NEXP * 2 * E_HID * E_LAT
    return EXPERT_GIB_MEASURED * GiB * 8 / params

def decode_bytes(T=1, ctx=0, uniq=None):
    """Weight + KV bytes one forward of T rows reads (decode / verify, T<=4)."""
    p = trunk_params()
    trunk = (p['gdp'] + p['dsa'] + p['moe_rest'] + p['dense'] + p['head']) * Q8 + p['moe_gate'] * 4 + T * D * Q8
    e_per = 2 * E_HID * E_LAT * expert_bpw() / 8
    u = uniq if uniq is not None else T * TOPK          # worst case: no expert shared between rows
    experts = N_MOE * u * e_per
    gdp_state = N_GDP * 2 * (24 * 64 * 128 * 4)        # RECALL read + write (nc_gdp_step 2442)
    idx = 0.0
    if ctx > 2048:                                      # nc_dsa_scores 1364: every key, 128 x fp16
        idx = N_DSA * T * ctx * (128 * 2 + 4 + 6 * 4)   # ikc read + score write + ~6 score passes (topk 1414)
    kv_sel = N_DSA * T * min(ctx, 2048) * 144 * 2      # Q4 K+V rows of the selected keys
    return dict(trunk=trunk, experts=experts, gdp_state=gdp_state, indexer=idx, kv=kv_sel,
                total=trunk + experts + gdp_state + idx + kv_sel)

def dispatches(T=1, ctx=4096, spec=False):
    """Dispatch count of encode_forward_fast (nc_engine.mm 2558-2650) + spec extras."""
    n = 2                                   # embed + first read2
    n += N_GDP * 4                          # multi_gemv6, gdp_step, wo gemv, write_read   (2274-2306)
    dsa = 6 + (4 if ctx > 2048 else 0)      # multi_gemv4, kv_write, [layernorm, multi_gemv2, scores, topk], part, merge, wo, write_read
    n += N_DSA * dsa
    n += N_MOE * 6 + 2                      # multi_gemv2, route, s1, s2, up_combine, write_read (+~2 read2)
    n += N_DENSE * 3
    n += 1                                  # lm head
    n += (2 * T + 1) if spec else 3         # argmax pairs (+copy_rows) / argmax + tok_to_ids
    if spec:
        n += 2 + 22 + 3                     # flush_ctx, restore, encode_mtp (~22), draft head (3)
    return n

# ---- measured anchors (repo evidence) ----
PLAIN_TOKS = 81.12          # docs/nano-r1/02_MAC_NATIVE_IQ3_ACCEPTANCE line 19
SPEC_TOKS_PROD = 107.7      # docs/research/nano-metal-memory-r1/FINAL-RESULT line 11 (8 prompts, k1)
ALPHA_PROD = 584 / 1012     # same doc, line 20
PREFILL = [(32606, 16.8888), (65366, 34.3470), (130916, 75.9744), (261986, 180.224)]   # acceptance doc table
VISION = [((448, 448), 4.862), ((1024, 1024), 48.201), ((560, 700), 114.293)]         # user report 2026-12-24

def pix_geom(w, h, image_size=1540, unit=28):     # nc_mmproj_common.hpp:79-89
    ratio = max(1.0, max(w, h) / image_size)
    al = lambda n: (max(1, int(round(n / ratio))) + unit - 1) // unit * unit
    W, H = al(w), al(h)
    return W, H, (W // 14) * (H // 14), (W // 28) * (H // 28)

def vision_counts(N, M):
    """Per-image work of nc_pixtral_forward.mm / nc_pixtral_linear.mm as written."""
    tile = 128
    lin_tiles_blk = 4 * (2048 // tile) + 2 * (6144 // tile) + 2048 // tile        # q,k,v,o + gate,up + down = 176
    lin_cb = 30 * lin_tiles_blk + 2048 // tile + 2048 // tile + 3072 // tile + 3072 // tile
    att_cb = 30 * 16 * math.ceil(N / tile) * 2                                    # forward.mm:39-64
    exp_softmax = 30 * 16 * N * N                                                 # forward.mm:57-63 host exp
    exp_silu = 30 * N * 6144                                                      # forward.mm:137
    bf16_expand = 30 * (4 * 2048 * 2048 + 3 * 2048 * 6144) + 2048 * 3072 + 3072 * 3072   # linear.mm:42-46
    gflop = 2 * (30 * N * (4 * 2048 * 2048 + 3 * 2048 * 6144) + N * 588 * 2048 + M * (8192 * 2048 + 2048 * 3072 + 3072 * 3072)) / 1e9
    gflop += 30 * 2 * 2 * N * N * 2048 / 1e9
    return dict(cb=lin_cb + att_cb, lin_cb=lin_cb, att_cb=att_cb, exp=exp_softmax + exp_silu,
                exp_softmax=exp_softmax, expand=bf16_expand, gflop=gflop)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    ok = True
    p = trunk_params()
    disk = trunk_bytes_on_disk()
    print('# A. weight ledger')
    print(f'trunk params {sum(p.values())/1e9:.3f} B; Q8_0 + F32 router -> {disk/GiB:.3f} GiB (measured {TRUNK_GIB_MEASURED} GiB)')
    print(f'expert bits per weight {expert_bpw():.3f} (IQ3_XXS 3.0625)')
    if abs(disk / GiB - TRUNK_GIB_MEASURED) > 0.08: ok = False; print('  !! trunk size model off')
    print('\n# B. decode bytes per forward (GB), ctx 4K unless stated')
    for T in (1, 2, 3, 4):
        b = decode_bytes(T, 4096)
        print(f'T={T}: trunk {b["trunk"]/1e9:.3f} experts {b["experts"]/1e9:.3f} gdp {b["gdp_state"]/1e9:.3f} total {b["total"]/1e9:.3f}  ratio {b["total"]/decode_bytes(1,4096)["total"]:.3f}')
    for ctx in (4096, 32768, 131072, 262144):
        b = decode_bytes(1, ctx)
        print(f'ctx {ctx:>6}: indexer {b["indexer"]/1e9:.3f} GB  total {b["total"]/1e9:.3f} GB  (+{(b["total"]/decode_bytes(1,4096)["total"]-1)*100:.1f}% vs 4K)')
    b1 = decode_bytes(1, 4096)['total']
    t_plain = 1e3 / PLAIN_TOKS
    print(f'\nplain {PLAIN_TOKS} tok/s -> {t_plain:.2f} ms/token -> effective {b1/1e9/(t_plain/1e3):.0f} GB/s (model bytes / measured time)')
    head = p['head'] * Q8
    print(f'LM head share of T=1 bytes: {head/b1*100:.1f}%; trunk share {decode_bytes(1,4096)["trunk"]/b1*100:.1f}%')
    print('\n# C. DMTP5 round model (bandwidth-proportional verify, calibrated on plain)')
    t_round_meas = (1 + ALPHA_PROD) / SPEC_TOKS_PROD * 1e3
    t_v2 = t_plain * decode_bytes(2, 4096)['total'] / b1
    print(f'k1 measured round {t_round_meas:.2f} ms; model verify T=2 {t_v2:.2f} ms -> draft+fixed {t_round_meas-t_v2:.2f} ms')
    if not (0.0 < t_round_meas - t_v2 < 1.5): ok = False; print('  !! DMTP round model off')
    fix = t_round_meas - t_v2
    print('k  alpha_chain        tokens/round  round_ms  tok/s (model)')
    for k, chain in ((1, [ALPHA_PROD]), (2, [ALPHA_PROD, 0.50]), (2, [ALPHA_PROD, 0.45]), (3, [ALPHA_PROD, 0.50, 0.45])):
        tok = 1 + sum(math.prod(chain[:i + 1]) for i in range(k))
        tr = t_plain * decode_bytes(k + 1, 4096)['total'] / b1 + fix + (k - 1) * 0.45
        print(f'{k}  {str(chain):<20} {tok:.3f}         {tr:.2f}    {tok/tr*1e3:.1f}')
    for alpha in (0.577, 0.65, 0.70, 0.75):
        print(f'k1 alpha {alpha:.3f}: {(1+alpha)/t_round_meas*1e3:.1f} tok/s; round -0.8 ms: {(1+alpha)/(t_round_meas-0.8)*1e3:.1f} tok/s')
    print('\n# D. dispatches per forward (source count, encode_forward_fast)')
    for T, ctx, spec in ((1, 4096, False), (1, 262144, False), (2, 4096, True)):
        print(f'T={T} ctx={ctx} spec={spec}: {dispatches(T, ctx, spec)} dispatches')
    print('\n# E. prefill (measured) and indexer quadratic traffic (model)')
    base = PREFILL[0][1] / PREFILL[0][0]
    for n, s in PREFILL:
        q = N_DSA * (n * n / 2) * (4 + 6 * 4) / 1e12    # score write + ~6 reads (scores/topk), TB
        print(f'n={n:>6}: {s:7.2f} s {n/s:6.0f} tok/s; linear part {n*base:6.1f} s; excess {s-n*base:5.1f} s; indexer score traffic {q:.2f} TB')
    print('\n# F. Vision as written (per image)')
    print('image        aligned   patches merged  sync CBs  host exp (1e9)  bf16 expand (1e9)  GPU GFLOP  measured s  s per CB')
    for (w, h), s in VISION:
        W, H, N, M = pix_geom(w, h)
        c = vision_counts(N, M)
        print(f'{w}x{h:<6} {W}x{H:<5} {N:>6} {M:>6} {c["cb"]:>8} {c["exp"]/1e9:>10.2f} {c["expand"]/1e9:>14.2f} {c["gflop"]:>12.0f} {s:>10.3f} {s/c["cb"]*1e3:>8.2f} ms')
    # isolated model: host exp ~4 ns, expand ~1 ns/elem, CB ~0.12 ms, GPU fp32 ~12 TFLOPS (all assumptions)
    print('isolated model (assumed 2.5 ns/exp, 1 ns/expanded weight, 0.12 ms/CB, 12 TFLOPS fp32):')
    for (w, h), s in VISION:
        W, H, N, M = pix_geom(w, h); c = vision_counts(N, M)
        est = c["exp"] * 2.5e-9 + c['expand'] * 1e-9 + c['cb'] * 0.12e-3 + c['gflop'] / 12000
        print(f'  {w}x{h}: model {est:6.1f} s vs measured {s:7.3f} s  (residual {s-est:+.1f} s)')
    print('\nmodel check:', 'PASS' if ok else 'FAIL')
    if a.check and not ok: sys.exit(1)

if __name__ == '__main__':
    main()
