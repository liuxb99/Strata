#!/usr/bin/env python3
"""NemoChonk-Nano-95B-A7B on a 128 GiB Mac: memory and decode-bandwidth ESTIMATES for 1 / 2 / 4 lanes at 256K.

Every number printed here is an ESTIMATE (theory + the engine's own allocation formulas), never a measurement.

Sources of the formulas (Niko1221/Strata @ 112694e6, engine/src/nemochonk/pack/metal/nc_engine.mm):
  * KV: kc/vc/ikc per DSA layer = ctx * (256*2 + 256*2 + 128*2) B, 8 DSA layers (FP16 K, V, indexer key).
  * scratch: alloc_scratch() buffer list, T = NC_TMAX (default 4096 = the prefill chunk), SCORES capped at 256 MiB.
  * GDP running state: CONVALL n_gdp*16896*3*4 B + RECALL n_gdp*196608*4 B, n_gdp = 32.
  * GGUF path: trunk tensors are COPIED into one private buffer (sec1, +repack); routed experts stay a zero-copy
    mmap (MAP_PRIVATE, read-only use) of the file, so several processes on one file can share those pages (NOT_VERIFIED on device).
  * MXFP4 GGUF experts are NOT accepted by the Metal GGUF loader today; the R1 design converts them once, offline,
    to a planar file that is again mmapped (so the expert bytes stay shared).  Treated here as shared file pages.
Model shape (nemochonk_family.py + loader): 28 MoE layers x 512 experts x (4096x768 up + 768x4096 down) = 90.19 B
expert params; the rest of the model ~5.0-5.6 B params; 10 routed experts per token.
"""
from __future__ import annotations

import argparse
import json

GIB = 1 << 30
EXPERT_PARAMS = 28 * 512 * 2 * 4096 * 768          # 90,194,313,216
ACTIVE_EXPERT_FRACTION = 10 / 512
TRUNK_ACTIVE_FRACTION = 4.82 / 5.63                 # trunk params read per token / all trunk params (token_embd is a row lookup) - ESTIMATE

QUANTS = {  # file bytes from the Xylolabs model card (decimal GB) and the expert bits of each ladder rung (ESTIMATE where mixed)
    "IQ3_XXS":   {"file_bytes": 40.60e9, "expert_bytes_per_param": 98 / 256,  "split_parts": 1, "card_kl": 0.09622, "card_top1": 87.75},
    "Q3_K_XL":   {"file_bytes": 45.53e9, "expert_bytes_per_param": 110 / 256, "split_parts": 2, "card_kl": 0.06522, "card_top1": 89.81},
    "MXFP4_MOE": {"file_bytes": 53.38e9, "expert_bytes_per_param": 17 / 32,   "split_parts": 2, "card_kl": 0.04279, "card_top1": 91.78},
    # upstream's own packs of the ORIGINAL (not uncensored) model, for reference
    "Strata-Ultra(.strata, original)":   {"file_bytes": 50_699_124_736, "trunk_gib_fixed": 4.95, "split_parts": 1, "card_kl": None, "card_top1": None},
    "Strata-Compact(.strata, original)": {"file_bytes": 38_153_666_560, "trunk_gib_fixed": 4.95, "split_parts": 1, "card_kl": None, "card_top1": None},
}


def scratch_bytes(T: int, ctx: int) -> int:
    f = 4
    per = 0
    per += 2 * (T * 3 * 3072 * f)                      # Sa Sb
    per += 3 * (T * 3072 * f)                          # X XH XS
    per += T * 18528 * f + T * 16896 * f               # PROJ CO
    per += T * 24 * 128 * f + T * 24 * 3 * 128 * f + T * 72 * f + T * 24 * f   # QN KN BETA DECAY
    per += 3 * (T * 1536 * f) + T * 3072 * f           # OG U UH UPD
    per += T * 4096 * f + 2 * (T * 256 * f) + T * 128 * f   # QB KB VB IKR
    per += T * 3072 * f + T * 512 * f + T * 4 * f      # QIN QI WI
    bq = max(1, min(T, 256, (256 << 20) // max(1, ctx * 4)))
    per += T * 2048 * f + bq * ctx * f + 2 * (T * 4096 * f)  # SEL SCORES ATT ATTH
    per += T * 512 * f + 2 * (T * 10 * 4)              # RL IDX WGT
    per += 2 * (T * 768 * f)                           # ZIN ZINH
    per += 3 * ((T * 10 + 8) * 4096 * f) + T * 10 * 768 * f   # HQ AQ AHQ YQ
    per += 2 * ((T * 10 + 8) * 4096 * 2)               # AQH AHQH
    per += T * 768 * f + T * 3072 * f + T * 768 * f + T * 3072 * f   # ZN XSH ZNH UPD2
    per += 2 * (T * 12288 * f) + 2 * (T * 4096 * f)    # HD HDH SH SHH
    per += 512 * 4 * 2 + 513 * 4 + 16 + (512 + T * 10) * 16 + T * 10 * 4   # MCNT MCUR MOFF MMETA MTILES MORD
    per += T * 4 + 8 * 262144 * 4 + 512 * 4 * 2 + 64   # IDS LOGITS PV PI OUTTOK
    n_gdp = 32
    per += n_gdp * 16896 * 3 * 4 + n_gdp * 196608 * 4  # CONVALL RECALL
    return per


def kv_bytes(ctx: int, kv_dtype_bytes: float = 2.0) -> int:
    return int(ctx * 8 * (256 + 256 + 128) * kv_dtype_bytes)


def split(q: dict) -> tuple[float, float]:
    """(expert_bytes, trunk_bytes) of a quant: ESTIMATE from the file size and the expert bits."""
    fb = float(q["file_bytes"])
    if "trunk_gib_fixed" in q:
        tb = q["trunk_gib_fixed"] * GIB
        return fb - tb, tb
    eb = EXPERT_PARAMS * q["expert_bytes_per_param"]
    return eb, fb - eb


def plan(quant: str, lanes: int, ctx: int, tmax: int, mode: str, kv_dtype_bytes: float, dmtp5: bool, system_reserve_gib: float,
         ram_gib: float, eff_bw_gbs: float) -> dict:
    q = QUANTS[quant]
    eb, tb = split(q)
    sc = scratch_bytes(tmax, ctx)
    kv = kv_bytes(ctx, kv_dtype_bytes)
    trunk_private = tb * 1.04                         # +repack slack (ESTIMATE)
    dm_shared = 1_075_544_064 if dmtp5 else 0
    dm_private = int(0.35 * GIB) if dmtp5 else 0      # nemochonk_fit.DMTP5_VRAM_GIB (Fast Partial-MTP)
    misc = 0.5 * GIB                                  # Metal library, PSOs, MPS caches, residency set, process (ESTIMATE)
    if mode == "processes":                           # N independent strata-nemochonk-metal processes on ONE file
        shared = eb + dm_shared
        private = lanes * (trunk_private + kv + sc + dm_private + misc)
    else:                                             # hypothetical in-engine batched slots (not in upstream; R2 work)
        shared = eb + dm_shared
        private = trunk_private + lanes * kv + sc * (1 + 0.25 * (lanes - 1)) + dm_private + misc
    total = shared + private
    budget = ram_gib * GIB - system_reserve_gib * GIB
    active_bytes = tb * TRUNK_ACTIVE_FRACTION + eb * ACTIVE_EXPERT_FRACTION
    single_tps = eff_bw_gbs * 1e9 / active_bytes
    if mode == "processes":
        aggregate = single_tps                         # each lane re-reads the trunk: bandwidth is shared, not multiplied
    else:
        per_step = tb * TRUNK_ACTIVE_FRACTION + eb * min(1.0, lanes * ACTIVE_EXPERT_FRACTION)
        aggregate = lanes * eff_bw_gbs * 1e9 / per_step
    return {
        "quant": quant, "lanes": lanes, "ctx": ctx, "mode": mode, "tmax": tmax, "kv_bytes_per_token": int(8 * 640 * kv_dtype_bytes),
        "experts_gib": round(eb / GIB, 2), "trunk_gib": round(tb / GIB, 2), "kv_gib_per_lane": round(kv / GIB, 2),
        "scratch_gib_per_lane": round(sc / GIB, 2), "shared_gib": round(shared / GIB, 2), "private_gib": round(private / GIB, 2),
        "total_gib": round(total / GIB, 2), "budget_gib": round(budget / GIB, 2), "headroom_gib": round((budget - total) / GIB, 2),
        "fits": total <= budget, "decode_bytes_per_token_gb": round(active_bytes / 1e9, 2),
        "decode_tps_single_estimate": round(single_tps, 1), "decode_tps_aggregate_estimate": round(aggregate, 1),
        "split_parts": q["split_parts"], "card_mean_kl": q["card_kl"], "card_top1_pct": q["card_top1"], "label": "ESTIMATE",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NemoChonk Nano 128 GiB Mac memory ESTIMATES")
    ap.add_argument("--ram-gib", type=float, default=128.0)
    ap.add_argument("--system-reserve-gib", type=float, default=16.0, help="macOS + Hermes + Monitor + Tailscale etc. (ESTIMATE; measure on the new Mac)")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--tmax", type=int, default=4096, help="NC_TMAX: prefill chunk / scratch rows")
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="2 = FP16 (engine today), 1 = INT8 (not in the Metal engine)")
    ap.add_argument("--no-dmtp5", action="store_true")
    ap.add_argument("--eff-bw-gbs", type=float, default=348.0,
                    help="effective decode bandwidth, calibrated from upstream's M5 Max Compact serve 66-68 tok/s (ESTIMATE)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for quant in QUANTS:
        for mode in ("processes", "batched"):
            for lanes in (1, 2, 4):
                if mode == "batched" and lanes == 1:
                    continue
                rows.append(plan(quant, lanes, a.ctx, a.tmax, mode, a.kv_bytes, not a.no_dmtp5, a.system_reserve_gib, a.ram_gib, a.eff_bw_gbs))
    if a.json:
        print(json.dumps(rows, indent=2))
        return 0
    hdr = f"{'quant':34} {'mode':9} {'lanes':>5} {'experts':>7} {'trunk':>6} {'kv/ln':>6} {'scr/ln':>6} {'total':>7} {'headroom':>8} {'tok/s 1':>7} {'tok/s agg':>9}"
    print("ALL VALUES ARE ESTIMATES (GiB unless noted); ctx", a.ctx, "TMAX", a.tmax, "KV bytes", a.kv_bytes)
    print(hdr)
    for r in rows:
        print(f"{r['quant']:34} {r['mode']:9} {r['lanes']:5d} {r['experts_gib']:7.2f} {r['trunk_gib']:6.2f} {r['kv_gib_per_lane']:6.2f} "
              f"{r['scratch_gib_per_lane']:6.2f} {r['total_gib']:7.2f} {r['headroom_gib']:8.2f} {r['decode_tps_single_estimate']:7.1f} {r['decode_tps_aggregate_estimate']:9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
