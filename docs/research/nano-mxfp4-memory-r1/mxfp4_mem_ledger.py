#!/usr/bin/env python3
"""Nano MXFP4 R1 physical-memory ledger (pure arithmetic, no Mac access).

Inputs are the user's live readings (GiB) and byte counts taken from source / the README of 232fbce47.
Every output line is tagged:
  MEASURED  = a reading the user supplied
  SOURCE    = a byte count fixed by source code / file geometry
  DERIVED   = arithmetic on MEASURED + SOURCE (no assumption)
  BOUND     = interval that holds under the stated assumption
  ESTIMATE  = depends on a NOT_VERIFIED assumption (named in the line)
Run:  python3 mxfp4_mem_ledger.py            (prints the ledger)
      python3 mxfp4_mem_ledger.py --check    (asserts the internal consistency; exit 1 on failure)
"""
import argparse, sys

GIB = 1 << 30
# ---- MEASURED (user, idle, same Mac, 4x256K, Q4 KV, DMTP5, Vision, Monitor) ----
IQ3 = dict(free=36.69, file=47.73, anon=33.47, wired=3.79, footprint=21.87, ready=59.08)
MX1 = dict(free=0.83, file=76.57, anon=39.75, wired=4.59, footprint=22.04, ready=70.914)
MX2 = dict(free=7.28, file=70.06)            # later idle sample, same process
MODEL_GROWTH = 11.90                         # user: model only grew 11.90 GiB
CHUNK_SPAN = 47.290                          # user: 4 Metal no-copy chunks cover 47.290 GiB
SEC1 = 5.07                                  # user + load log: trunk copy buffer
SLOT3 = 13.279                               # user: three extra slots, identical in both versions
# ---- SOURCE ----
SHARD_BYTES = 44_928_319_200 + 8_454_223_264          # README 232fbce47
DMTP_BYTES = 1_075_544_064                             # receipt test fixture
EXPERT_BYTES = 28 * 2 * 512 * 1_671_168                # 28 MoE layers x {up,down} x 512 x 1,671,168 B
READY_LIMIT, READY_RESERVE, READY_ACTUAL = 91_268_055_040, 10_737_418_240, 76_143_673_344
H3_REQUIRED = 2_373_718 * 16_384                       # mac_memory_ledger.py REQUIRED
# per-option savings (GiB). P1/P4 from nano-metal-memory-r0 nano_mem_ledger.py --plan (device bytes)
P1_P1, P1_P2, P4 = 9.068, 6.045, 0.708
IDX_Q4 = 4 * 8 * 262_144 * (256 - 72) / GIB            # indexer FP16 256 B/token -> Q4_0 72 B/token, 4 slots x 8 DSA layers

def g(b): return b / GIB

def ledger():
    L = []
    add = lambda tag, k, v: L.append((tag, k, v))
    shards, dmtp, experts = g(SHARD_BYTES), g(DMTP_BYTES), g(EXPERT_BYTES)
    nonexp = shards - experts
    inside = CHUNK_SPAN - experts
    outside = shards - CHUNK_SPAN
    add("SOURCE", "MXFP4 shards mapped (GiB)", shards)
    add("SOURCE", "expert payload (GiB)", experts)
    add("DERIVED", "non-expert bytes in shards (GiB)", nonexp)
    add("DERIVED", "non-expert inside no-copy chunks (GiB)", inside)
    add("DERIVED", "non-expert outside chunks (GiB)", outside)
    add("SOURCE", "DMTP pack mapped (GiB)", dmtp)
    # Strata-mapped resident file pages: lower = residency-held chunk span + DMTP, upper = whole files
    lo, hi = CHUNK_SPAN + dmtp, shards + dmtp
    iq3_file = shards - MODEL_GROWTH
    lo3, hi3 = CHUNK_SPAN - MODEL_GROWTH + dmtp, iq3_file + dmtp
    add("BOUND", "MX: Strata file-backed resident [lo] (assumes residency keeps chunk pages in core)", lo)
    add("BOUND", "MX: Strata file-backed resident [hi]", hi)
    add("BOUND", "MX: other file cache [min] = file - hi", MX1["file"] - hi)
    add("BOUND", "MX: other file cache [max] = file - lo", MX1["file"] - lo)
    add("BOUND", "IQ3: other file cache [min]", IQ3["file"] - hi3)
    add("BOUND", "IQ3: other file cache [max]", IQ3["file"] - lo3)
    d_other_file = (MX1["file"] - hi) - (IQ3["file"] - hi3)
    add("DERIVED", "delta other file cache (same bound both sides)", d_other_file)
    other_anon_mx, other_anon_iq = MX1["anon"] - MX1["footprint"], IQ3["anon"] - IQ3["footprint"]
    add("ESTIMATE", "MX: other-process anon = anon - 8080 footprint (assumes footprint ~ in-core anon)", other_anon_mx)
    add("ESTIMATE", "IQ3: other-process anon", other_anon_iq)
    d = {k: MX1[k] - IQ3[k] for k in ("free", "file", "anon", "wired", "footprint", "ready")}
    for k, v in d.items(): add("DERIVED", f"delta {k}", v)
    add("DERIVED", "sum(delta file+anon+wired)", d["file"] + d["anon"] + d["wired"])
    add("DERIVED", "residual vs -delta free", -d["free"] - (d["file"] + d["anon"] + d["wired"]))
    add("DERIVED", "split delta file: model", MODEL_GROWTH)
    add("DERIVED", "split delta file: not Strata (the ~17 GiB)", d["file"] - MODEL_GROWTH)
    add("DERIVED", "split delta anon: 8080 footprint", d["footprint"])
    add("ESTIMATE", "split delta anon: other processes", d["anon"] - d["footprint"])
    add("DERIVED", "MX2-MX1 free", MX2["free"] - MX1["free"])
    add("DERIVED", "MX2-MX1 file", MX2["file"] - MX1["file"])
    add("BOUND", "MX2 other file cache [min]", MX2["file"] - hi)
    # READY admission
    head = READY_LIMIT - READY_RESERVE - READY_ACTUAL
    add("SOURCE", "READY headroom now (GiB)", g(head))
    add("DERIVED", "READY slots+DMTP+misc = READY - chunks - sec1", MX1["ready"] - CHUNK_SPAN - SEC1)
    add("DERIVED", "IQ3 chunk span implied = READY_iq3 - (READY_mx - chunks)", IQ3["ready"] - (MX1["ready"] - CHUNK_SPAN))
    # H3 projection
    h3 = g(H3_REQUIRED)
    add("SOURCE", "H3 required strict free (GiB)", h3)
    base = MX1["free"] + d_other_file + (d["anon"] - d["footprint"])
    add("ESTIMATE", "A: free if non-Strata cache+anon back to IQ3 level", base)
    s12_lo, s12_hi = inside, nonexp
    for name, extra in (("A+S1S2[min]", s12_lo), ("A+S1S2[max]", s12_hi),
                        ("A+S1S2[min]+P1(P=1)", s12_lo + P1_P1), ("A+S1S2[max]+P1(P=1)", s12_hi + P1_P1),
                        ("A+S1S2[min]+P1(P=1)+P4", s12_lo + P1_P1 + P4), ("A+S1S2[min]+P1(P=2)+P4", s12_lo + P1_P2 + P4)):
        add("ESTIMATE", f"{name}: free / margin to H3", (base + extra, base + extra - h3))
    add("SOURCE", "indexer FP16->Q4_0 saving, 4 slots (lossy)", IDX_Q4)
    return L, dict(d=d, inside=inside, outside=outside, nonexp=nonexp, base=base, h3=h3, head=g(head),
                   d_other_file=d_other_file)

def check(v):
    ok = True
    def t(c, m):
        nonlocal ok
        if not c: print("FAIL", m); ok = False
    t(abs(v["inside"] - 2.665) < 0.01, "inside-chunk non-expert ~2.665 (user figure)")
    t(abs(g(EXPERT_BYTES) - 44.625) < 0.001, "expert payload 44.625")
    t(abs(v["d"]["ready"] - MODEL_GROWTH) < 0.1, "READY growth ~ model growth")
    t(abs(-v["d"]["free"] - (v["d"]["file"] + v["d"]["anon"] + v["d"]["wired"])) < 0.1, "free drop closed by file+anon+wired")
    t(16.5 < v["d_other_file"] < 17.5, "non-Strata file growth ~17 GiB")
    t(abs(IDX_Q4 - 1.4375) < 1e-9, "indexer Q4 saving 1.4375 (user figure)")
    t(v["base"] < v["h3"], "cleanup alone cannot reach H3")
    return ok

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    L, v = ledger()
    for tag, k, val in L:
        s = f"{val[0]:8.3f} / {val[1]:+7.3f}" if isinstance(val, tuple) else f"{val:8.3f}"
        print(f"{tag:8s} {k:<82s} {s}")
    if a.check:
        r = check(v); print("CHECK", "PASS" if r else "FAIL"); sys.exit(0 if r else 1)
