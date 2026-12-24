#!/usr/bin/env python3
"""Nano Metal per-slot buffer ledger (static model of nc_engine.mm @ a113f4a7).

Reproduces the sizes that alloc_scratch / alloc_fast / load_mtp / make_execution_slot
ask Metal for, page-rounded (16 KiB). No Mac, model or GPU needed.

  python3 nano_mem_ledger.py --check            # compare with recorded Mac anchors
  python3 nano_mem_ledger.py --tmax 2048 --ctx 262144 --kv fp16 --dmtp --slots 4
  python3 nano_mem_ledger.py --plan             # R0 option savings table

Static analysis only: device allocation (MTLDevice.currentAllocatedSize), not
physical footprint. Owner-only weights are not modelled byte-by-byte (see doc 02).
"""
import argparse

PAGE = 16384
MiB, GiB = 1 << 20, 1 << 30
N_DSA, N_GDP = 8, 32
KV_ROW = {"fp16": 512, "q8_0": 272, "q4_0": 144}   # bytes per token per K (or V) per DSA layer
IK_ROW = 256                                          # indexer K, FP16 128-d


def pg(b):
    return (b + PAGE - 1) // PAGE * PAGE


def main_scratch(T, ctx):
    q = (256 * MiB) // (ctx * 4)
    bq = max(1, min(T, 256, q))
    return [
        ("Sa", T*3*3072*4), ("Sb", T*3*3072*4), ("X", T*3072*4), ("XH", T*3072*4), ("XS", T*3072*4),
        ("PROJ", T*18528*4), ("CO", T*16896*4), ("QN", T*24*128*4), ("KN", T*24*3*128*4),
        ("BETA", T*72*4), ("DECAY", T*24*4), ("OG", T*1536*4), ("U", T*1536*4), ("UH", T*1536*4),
        ("UPD", T*3072*4), ("QB", T*4096*4), ("KB", T*256*4), ("VB", T*256*4), ("IKR", T*128*4),
        ("QIN", T*3072*4), ("QI", T*512*4), ("WI", T*16), ("SEL", T*2048*4), ("SCORES", bq*ctx*4),
        ("ATT", T*4096*4), ("ATTH", T*4096*4), ("RL", T*512*4), ("IDX", T*40), ("WGT", T*40),
        ("ZIN", T*768*4), ("ZINH", T*768*4), ("HQ", (T*10+8)*4096*4), ("AQ", (T*10+8)*4096*4),
        ("AHQ", (T*10+8)*4096*4), ("YQ", T*10*768*4), ("AQH", (T*10+8)*4096*2), ("AHQH", (T*10+8)*4096*2),
        ("ZN", T*768*4), ("XSH", T*3072*4), ("ZNH", T*768*4), ("UPD2", T*3072*4), ("HD", T*12288*4),
        ("HDH", T*12288*4), ("SH", T*4096*4), ("SHH", T*4096*4), ("MCNT", 2048), ("MCUR", 2048),
        ("MOFF", 2052), ("MMETA", 16), ("MTILES", (512+T*10)*16), ("MORD", T*40), ("IDS", T*4),
        ("LOGITS", 8*262144*4), ("PV", 2048), ("PI", 2048), ("OUTTOK", 64),
        ("QKV", T*(4096+256+256+128)*4), ("MOEF", T*1280*4), ("QIW", T*516*4),
        ("PACC", 64*8*16*256*4), ("PML", 64*8*16*2*4), ("SMGRP", 64*24), ("SMMETA", 16),
    ]


def gdp_state():
    return [("CONVALL", N_GDP*16896*3*4), ("RECALL", N_GDP*196608*4)]


def kv(ctx, fmt):
    out = []
    for i in range(N_DSA):
        out += [(f"K[{i}]", ctx*KV_ROW[fmt]), (f"V[{i}]", ctx*KV_ROW[fmt]), (f"IK[{i}]", ctx*IK_ROW)]
    return out


def mps(T):
    return [("XHH", T*12288*2), ("WHH", 116000000), ("WHF", 8000000)]


def dmtp(T, W=16384, hist=8):
    return [
        ("PAIR", T*6144*4), ("PAIRH", T*6144*4), ("U0", T*3072*4), ("U1", T*3072*4), ("HM", T*3072*4),
        ("HROWS", 16*3072*4), ("HFINP", T*3072*4), ("DLG", 32768*4), ("IDSM", T*4), ("MBUF", 16),
        ("DTOKS", 64), ("RHIST", hist*N_GDP*196608*4), ("CHIST", hist*N_GDP*16896*3*4),
        ("MTP_KC", W*256), ("MTP_VC", W*256), ("MTP_KS", W*4), ("MTP_VS", W*4),
    ]


def proxy():
    TL, ROWS, CTX = 528, 16896, 512
    return [
        ("PROXY_DVOCAB", ROWS*4), ("PROXY_CODES", TL*48*32*16), ("PROXY_SCALES", TL*48*32*4),
        ("PROXY_XROT", 3072*4), ("PROXY_XH", 3072*2), ("PROXY_XSUM", 96*4), ("PROXY_TM", TL*4),
        ("PROXY_TZ", TL*4), ("PROXY_CVAL", TL*16), ("PROXY_CROW", TL*16), ("PROXY_OUT", 64),
        ("PROXY_CTX_ROWS", CTX*4), ("PROXY_CTX_TOKS", CTX*4),
    ]


def slot(T, ctx, fmt="fp16", with_dmtp=True, hist=8):
    g = {"main_scratch": main_scratch(T, ctx), "gdp_state": gdp_state(), "kv": kv(ctx, fmt), "mps_lazy": mps(T)}
    if with_dmtp:
        g["dmtp"] = dmtp(T, hist=hist)
        g["proxy"] = proxy()
    return g


def total(groups):
    return sum(pg(b) for L in groups.values() for _, b in L)


ANCHORS = [  # (label, measured bytes, model bytes)
    ("B2 4x64K-4x32K /4 (TMAX4096, no DMTP)", (68465147904-66988752896)/4,
     lambda: total(slot(4096, 65536, with_dmtp=False)) - total(slot(4096, 32768, with_dmtp=False))),
    ("B2 4x128K-4x32K /4", (71417937920-66988752896)/4,
     lambda: total(slot(4096, 131072, with_dmtp=False)) - total(slot(4096, 32768, with_dmtp=False))),
    ("B2 4x256K-4x32K /4", (77323517952-66988752896)/4,
     lambda: total(slot(4096, 262144, with_dmtp=False)) - total(slot(4096, 32768, with_dmtp=False))),
    ("B2 4x32K-2x32K /2 (one 32K slot)", (66988752896-55141351424)/2,
     lambda: total(slot(4096, 32768, with_dmtp=False))),
    ("B4 a113f4a7 (after-before)/3 (TMAX2048, DMTP, FP16, 256K)", (69605621760-50716393472)/3,
     lambda: total(slot(2048, 262144, "fp16"))),
    ("Q4 deploy: FP16 minus Q4_0 device (4 slots)", 69606670336-63432654848,
     lambda: 4*(total(slot(2048, 262144, "fp16")) - total(slot(2048, 262144, "q4_0")))),
]


def check():
    worst = 0.0
    for label, meas, model in ANCHORS:
        m = model()
        d = (m - meas) / MiB
        worst = max(worst, abs(d))
        print(f"{label:58s} measured {meas/MiB:10.1f} MiB  model {m/MiB:10.1f} MiB  diff {d:+.2f} MiB")
    print(f"worst |diff| = {worst:.2f} MiB")
    return worst < 1.0


def plan():
    """Device bytes for 4 slots x 256K, TMAX 2048, DMTP on, FP16 KV (a113f4a7 shape)."""
    def grp(g, k):
        return sum(pg(b) for _, b in g.get(k, []))
    base = slot(2048, 262144, "fp16")
    full = total(base)

    def decode_slot(hist):
        d = slot(16, 262144, "fp16", hist=hist)
        d["mps_lazy"] = []        # XHH/WHH/WHF serve only the M>=128 (prefill) MPS paths
        return d

    def workspace():
        # one prefill lease: T=2048 scratch minus what every slot keeps, plus MPS lazy buffers
        w = grp(base, "main_scratch") - grp(slot(16, 262144), "main_scratch") + grp(base, "mps_lazy")
        tdep = ("PAIR", "PAIRH", "U0", "U1", "HM", "HFINP", "IDSM")
        w += sum(pg(b) for n, b in dmtp(2048) if n in tdep) - sum(pg(b) for n, b in dmtp(16) if n in tdep)
        return w

    W = workspace()
    b4 = 4 * full
    p1 = 4 * total(decode_slot(8)) + W
    p14 = 4 * total(decode_slot(2)) + W
    p4 = 4 * total(slot(2048, 262144, "fp16", hist=2))
    print(f"baseline 4 slots (a113f4a7, FP16)                {b4/GiB:7.3f} GiB  (+ owner weights, not modelled)")
    print(f"one prefill workspace W                          {W/GiB:7.3f} GiB")
    print(f"decode-only slot (T<=16, hist 8 / hist 2)        {total(decode_slot(8))/GiB:7.3f} / {total(decode_slot(2))/GiB:7.3f} GiB")
    print(f"P1 lease (P=1): 4 slots                          {p1/GiB:7.3f} GiB  saving {(b4-p1)/GiB:6.3f}")
    print(f"P1 lease (P=2): 4 slots                          {(p1+W)/GiB:7.3f} GiB  saving {(b4-p1-W)/GiB:6.3f}")
    print(f"P4 DMTP history 8->2 only                        {p4/GiB:7.3f} GiB  saving {(b4-p4)/GiB:6.3f}")
    print(f"P1(P=1)+P4                                       {p14/GiB:7.3f} GiB  saving {(b4-p14)/GiB:6.3f}")
    for fmt in ("fp16", "q8_0", "q4_0"):
        print(f"KV {fmt:5s} 4x256K: {4*sum(b for _, b in kv(262144, fmt))/GiB:6.3f} GiB")
    print(f"KV K8V4 4x256K: {4*262144*N_DSA*(272+144+256)/GiB:6.3f} GiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--tmax", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--kv", default="fp16", choices=list(KV_ROW))
    ap.add_argument("--dmtp", action="store_true")
    ap.add_argument("--hist", type=int, default=8)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--buffers", action="store_true", help="print every buffer")
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if check() else 1)
    if a.plan:
        plan(); raise SystemExit(0)
    g = slot(a.tmax, a.ctx, a.kv, a.dmtp, a.hist)
    for name, L in g.items():
        s = sum(pg(b) for _, b in L)
        print(f"{name:13s} {s/MiB:10.1f} MiB")
        if a.buffers:
            for n, b in sorted(L, key=lambda x: -x[1]):
                print(f"    {n:16s} {pg(b)/MiB:10.2f} MiB")
    t = total(g)
    print(f"per slot      {t/MiB:10.1f} MiB = {t/GiB:.3f} GiB;  x{a.slots} = {a.slots*t/GiB:.3f} GiB")
