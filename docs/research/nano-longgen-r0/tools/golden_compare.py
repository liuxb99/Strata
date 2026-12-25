#!/usr/bin/env python3
"""Compare two teacher-forced golden outputs of the same token sequence (E1/E2/E3 of the R0 matrix).

  golden_compare.py REF.bin CAND.bin [--cand-teacher-is-ref] [--csv per_pos.csv] [--json summary.json]

REF and CAND are <id>.bin files written by `strata-nemochonk-metal --golden-in/--golden-out` for the SAME
<id>.tids.bin sequence under two configurations (e.g. --ctx 16384 vs --ctx 262144, --kv fp16 vs --kv q4_0).
For the KL / logit-difference columns, CAND must have been run with REF's own top-64 ids as the teacher ids
(make_golden_input.py --teacher-from REF.bin); pass --cand-teacher-is-ref to assert that.

Reported per position: bitwise equality of the whole record, top-1 agreement, top-k overlap (1/5/10/64),
max |logit| difference on REF's top-64, KL(REF||CAND) on REF's top-64 plus one tail bucket (a lower bound of the
full KL), the entropy of each side estimated from its top-64 plus a uniform tail (an upper bound), and the first
position where each kind of difference appears.  Buckets follow the "used length" groups of the R0 plan.
Pure numpy; no model, no GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_io import read_out  # noqa: E402

VOCAB = 262144
BUCKETS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
KL_THRESHOLDS = (1e-4, 1e-3, 1e-2, 1e-1)


def _probs(vals, lse):
    return np.exp(vals.astype(np.float64) - lse.astype(np.float64)[:, None])


def entropy_upper(recs):
    """Entropy from the top-64 probabilities plus the tail mass spread uniformly over the other V-64 ids."""
    p = _probs(recs["vals"], recs["lse"])
    p = np.clip(p, 1e-300, 1.0)
    head = -(p * np.log(p)).sum(axis=1)
    tail = np.clip(1.0 - p.sum(axis=1), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        tail_term = np.where(tail > 0, -tail * np.log(tail / (VOCAB - 64)), 0.0)
    return head + tail_term, tail


def kl_top64(ref, cand):
    """KL(ref||cand) over ref's top-64 ids plus one merged tail bucket: a lower bound of the full KL (log-sum inequality)."""
    pr = _probs(ref["vals"], ref["lse"])
    pc = _probs(cand["at"], cand["lse"])
    pr = np.clip(pr, 1e-300, 1.0)
    pc = np.clip(pc, 1e-300, 1.0)
    head = (pr * (np.log(pr) - np.log(pc))).sum(axis=1)
    tr = np.clip(1.0 - pr.sum(axis=1), 1e-300, 1.0)
    tc = np.clip(1.0 - pc.sum(axis=1), 1e-300, 1.0)
    return head + tr * (np.log(tr) - np.log(tc))


def overlap(a_ids, b_ids, k):
    return np.array([len(set(a[:k].tolist()) & set(b[:k].tolist())) / k for a, b in zip(a_ids, b_ids)])


def first_index(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


def compare(ref, cand, cand_teacher_is_ref=False):
    if ref.size != cand.size:
        raise ValueError(f"different lengths: {ref.size} vs {cand.size}")
    n = int(ref.size)
    bitwise = (ref.tobytes() == cand.tobytes())
    rec_equal = np.array([ref[i].tobytes()[:4 + 256 + 256] == cand[i].tobytes()[:4 + 256 + 256] for i in range(n)])
    top1 = ref["ids"][:, 0] == cand["ids"][:, 0]
    ov = {k: overlap(ref["ids"], cand["ids"], k) for k in (1, 5, 10, 64)}
    h_ref, tail_ref = entropy_upper(ref)
    h_cand, tail_cand = entropy_upper(cand)
    lse_diff = np.abs(ref["lse"].astype(np.float64) - cand["lse"].astype(np.float64))
    out = {"positions": n, "bitwise_identical_file": bitwise,
           "first_record_diff": first_index(~rec_equal), "first_top1_diff": first_index(~top1),
           "top1_agree": float(top1.mean()) if n else None,
           "overlap_mean": {str(k): float(v.mean()) for k, v in ov.items()},
           "entropy_ref_mean": float(h_ref.mean()), "entropy_cand_mean": float(h_cand.mean()),
           "lse_absdiff_max": float(lse_diff.max()) if n else None}
    per = {"pos": np.arange(n), "rec_equal": rec_equal, "top1": top1, "ov5": ov[5], "ov64": ov[64],
           "H_ref": h_ref, "H_cand": h_cand, "tail_ref": tail_ref, "tail_cand": tail_cand, "lse_absdiff": lse_diff}
    if cand_teacher_is_ref:
        kl = kl_top64(ref, cand)
        dlog = np.abs(ref["vals"].astype(np.float64) - cand["at"].astype(np.float64)).max(axis=1)
        per["kl"] = kl
        per["max_logit_absdiff"] = dlog
        out["kl_mean"] = float(kl.mean())
        out["kl_max"] = float(kl.max())
        out["kl_argmax_pos"] = int(kl.argmax())
        out["max_logit_absdiff"] = float(dlog.max())
        out["first_kl_above"] = {str(t): first_index(kl > t) for t in KL_THRESHOLDS}
    buckets = []
    for lo, hi in zip(BUCKETS, BUCKETS[1:]):
        if lo >= n:
            break
        sl = slice(lo, min(hi, n))
        b = {"from": lo, "to": min(hi, n), "top1_agree": float(top1[sl].mean()),
             "ov5": float(ov[5][sl].mean()), "H_ref": float(h_ref[sl].mean()), "H_cand": float(h_cand[sl].mean())}
        if cand_teacher_is_ref:
            b["kl_mean"] = float(per["kl"][sl].mean())
            b["kl_p99"] = float(np.quantile(per["kl"][sl], 0.99))
        buckets.append(b)
    out["buckets"] = buckets
    if n > 2056:  # the DSA dense -> sparse switch: a query at position p sees p+1 keys, sparse when p+1 > 2048
        w = slice(2040, 2056)
        out["dsa_boundary_2040_2056"] = {"top1_agree": float(top1[w].mean()), "rec_equal": int(rec_equal[w].sum()),
                                         **({"kl_mean": float(per["kl"][w].mean())} if cand_teacher_is_ref else {})}
    return out, per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--cand-teacher-is-ref", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ref, cand = read_out(a.ref), read_out(a.cand)
    summary, per = compare(ref, cand, a.cand_teacher_is_ref)
    summary["ref"], summary["cand"] = str(a.ref), str(a.cand)
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n", encoding="utf-8")
    print(text)
    if a.csv:
        keys = list(per)
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for i in range(len(per["pos"])):
                w.writerow([(float(per[k][i]) if isinstance(per[k][i], (np.floating, float)) else int(per[k][i])) for k in keys])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
