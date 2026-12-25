#!/usr/bin/env python3
"""Layer-by-layer comparison of two `--trace` files (E2: first divergent block).

  trace_diff.py A.trace B.trace --tokens-per-call T [--blocks-per-call B] [--json out.json]

`strata-nemochonk-metal --trace FILE` writes, after every block of every forward call, the block's wide-residual
stream: T rows x 3 streams x 3072 float32 (nc_engine.mm trace_flush).  Two runs of the SAME token sequence with
the SAME --prompts slicing (use --all-logits, which slices by 8) give files of the same layout.  This tool walks
both files record by record (a record = one block of one call = T*3*3072 floats) and reports, for each record,
the max abs and max relative difference, and the first record / row / stream where they differ.  With
--blocks-per-call (44 on the Nano Metal engine: 40 trunk blocks + head-side records; check the stderr of the
run) the record index is mapped to (call, block).  Reads in chunks, so multi-GB traces are fine.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROW = 3 * 3072


def iter_records(path, floats_per_record):
    with open(path, "rb") as f:
        while True:
            buf = f.read(floats_per_record * 4)
            if not buf:
                return
            if len(buf) != floats_per_record * 4:
                raise ValueError(f"{path}: truncated record")
            yield np.frombuffer(buf, "<f4")


def diff(a_path, b_path, T, blocks_per_call=None, rel_floor=1e-6):
    fpr = T * ROW
    for p in (a_path, b_path):
        if os.path.getsize(p) % (fpr * 4):
            raise ValueError(f"{p}: size is not a whole number of {T}-row records")
    out = {"records": 0, "first_diff": None, "first_nonfinite": None, "per_record": []}
    for r, (a, b) in enumerate(zip(iter_records(a_path, fpr), iter_records(b_path, fpr))):
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        nonfinite = int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum())
        denom = np.maximum(np.abs(a.astype(np.float64)), rel_floor)
        rec = {"record": r, "max_abs": float(np.nanmax(d)) if d.size else 0.0,
               "max_rel": float(np.nanmax(d / denom)) if d.size else 0.0,
               "rms_a": float(np.sqrt(np.mean(a.astype(np.float64) ** 2))), "nonfinite": nonfinite}
        if blocks_per_call:
            rec["call"], rec["block"] = divmod(r, blocks_per_call)
        if out["first_diff"] is None and rec["max_abs"] > 0:
            flat = int(np.argmax(d > 0))
            row, rem = divmod(flat, ROW)
            stream, dim = divmod(rem, 3072)
            out["first_diff"] = {**rec, "row": row, "stream": stream, "dim": dim}
        if out["first_nonfinite"] is None and nonfinite:
            out["first_nonfinite"] = rec
        out["per_record"].append(rec)
        out["records"] = r + 1
    if os.path.getsize(a_path) != os.path.getsize(b_path):
        out["size_mismatch"] = [os.path.getsize(a_path), os.path.getsize(b_path)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tokens-per-call", type=int, required=True)
    ap.add_argument("--blocks-per-call", type=int)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = diff(a.a, a.b, a.tokens_per_call, a.blocks_per_call)
    text = json.dumps(res, indent=1)
    if a.json:
        with open(a.json, "w") as f:
            f.write(text + "\n")
    short = {k: v for k, v in res.items() if k != "per_record"}
    print(json.dumps(short, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
