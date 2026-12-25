#!/usr/bin/env python3
"""Score the Strata Nano Metal engine with the Basalt quality suite (the method behind capy-flash's and Basalt's
Mistral 5 Nano numbers: teacher-forced log-probabilities against Mistral's own vLLM, mean KLD, top-1, PPL ratio,
conversation bootstrap).  Nothing here re-implements the scorer: Basalt's unmodified tools/quality_suite/score.py
(MIT) reads what this bridge writes.

  1) strata_quality_bridge.py make-inputs REF.safetensors IN_DIR [--smoke] [--max-context 34000]
        -> IN_DIR/conv_N.tids.bin: the conversation's exact token ids and, per position, the reference's top-K ids
           (<=256, padded with -1).  Ids are copied, never re-tokenized.
  2) on the Mac (isolated, mac_sweep-style guard):
        NC_GOLDEN_TEACHER_K=256 strata-nemochonk-metal ... --ctx C --kv K --golden-in IN_DIR --golden-out OUT_DIR
        -> OUT_DIR/conv_N.k256.bin  (research option of this branch; 1540-byte records)
  3) strata_quality_bridge.py to-basalt REF.safetensors OUT_DIR TXT_DIR
        -> TXT_DIR/conv_N.txt in Basalt's text row format: `pos target lp_target lse id:lp ...` with the log-probs at
           every reference id plus Strata's own top-64 (so Basalt takes Strata's argmax as its top-1)
  4) python3 BASALT/tools/quality_suite/score.py REF.safetensors --basalt TXT_DIR/conv_*.txt [--smoke] --json s.json
     paired A/B (e.g. --kv q4_0 vs fp16):  ... --basalt A/conv_*.txt --basalt2 B/conv_*.txt

Reference: basalt-quality-v2 `ref_mistral5_nano_assistant.safetensors` (Mistral's vLLM fork, BF16 activations and KV,
417 conversations, 491,059 assistant rows), per Basalt docs/precision/mistral5.md.  Get it on a machine that may
download; it is a reference file, not model weights.
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

V = 262144
K = 256
REC256 = np.dtype([("lse", "<f4"), ("ids", "<i4", (64,)), ("vals", "<f4", (64,)), ("at", "<f4", (K,))])
assert REC256.itemsize == 1540


def load_ref(path):
    from safetensors.numpy import load_file
    return load_file(path)


def smoke_convs(conv_off, stride=20, max_len=5000):
    """Identical to Basalt tools/quality_suite/common.py smoke_convs (kept in sync by test)."""
    n = len(conv_off) - 1
    return [c for c in range(n) if c % stride == 0 and conv_off[c + 1] - conv_off[c] < max_len]


def selected(t, smoke, max_context, only=None):
    off = t["conv_off"]
    convs = smoke_convs(off) if smoke else list(range(len(off) - 1))
    if only:
        convs = [c for c in convs if c in only]
    keep, skipped = [], []
    for c in convs:
        (keep if off[c + 1] - off[c] <= max_context else skipped).append(c)
    return keep, skipped


def make_inputs(ref, out_dir, smoke=False, max_context=34000, only=None):
    t = load_ref(ref)
    off, ro, tok, ids = t["conv_off"], t["row_off"], t["tokens"], t["topk_ids"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep, skipped = selected(t, smoke, max_context, only)
    for c in keep:
        a, b = int(off[c]), int(off[c + 1])
        n = b - a
        teach = -np.ones((n, K), dtype="<i4")
        for i in range(a, b):
            s, e = int(ro[i]), int(ro[i + 1])
            if e > s:
                teach[i - a, : e - s] = ids[s:e]
        with open(out / f"conv_{c}.tids.bin", "wb") as f:
            f.write(struct.pack("<i", n))
            f.write(tok[a:b].astype("<i4").tobytes())
            f.write(teach.tobytes())
    return keep, skipped


def read_k256(path):
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<i", raw, 0)[0]
    if len(raw) != 4 + n * REC256.itemsize:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {4 + n * REC256.itemsize} for n={n}")
    return np.frombuffer(raw, REC256, n, 4)


def to_basalt(ref, golden_dir, txt_dir, smoke=False, max_context=34000, only=None):
    t = load_ref(ref)
    off, ro, tok, ids = t["conv_off"], t["row_off"], t["tokens"], t["topk_ids"]
    keep, _ = selected(t, smoke, max_context, only)
    out = Path(txt_dir)
    out.mkdir(parents=True, exist_ok=True)
    done, nan_rows = [], 0
    for c in keep:
        g = Path(golden_dir) / f"conv_{c}.k256.bin"
        if not g.exists():
            continue
        rec = read_k256(g)
        a, b = int(off[c]), int(off[c + 1])
        if len(rec) != b - a:
            raise ValueError(f"{g}: {len(rec)} positions, reference conversation has {b - a}")
        lines = []
        for i in range(a, b - 1):
            s, e = int(ro[i]), int(ro[i + 1])
            if e == s:
                continue
            r = rec[i - a]
            lse = float(r["lse"])
            d = {}
            for j, ref_id in enumerate(ids[s:e]):
                v = float(r["at"][j])
                if math.isnan(v):
                    nan_rows += 1
                    continue
                d[int(ref_id)] = v - lse
            for j in range(64):
                d.setdefault(int(r["ids"][j]), float(r["vals"][j]) - lse)
            target = int(tok[i + 1])
            lp_t = d.get(target, min(d.values()))
            lines.append(f"{i - a} {target} {lp_t:.7g} {lse:.7g} " + " ".join(f"{k}:{v:.7g}" for k, v in d.items()))
        (out / f"conv_{c}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        done.append(c)
    return done, nan_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-inputs")
    m.add_argument("ref"); m.add_argument("in_dir")
    tb = sub.add_parser("to-basalt")
    tb.add_argument("ref"); tb.add_argument("golden_dir"); tb.add_argument("txt_dir")
    for p in (m, tb):
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--max-context", type=int, default=34000)
        p.add_argument("--convs", default="", help="comma-separated conversation numbers (subset)")
    a = ap.parse_args(argv)
    only = {int(x) for x in a.convs.split(",") if x.strip()} or None
    if a.cmd == "make-inputs":
        keep, skipped = make_inputs(a.ref, a.in_dir, a.smoke, a.max_context, only)
        print(f"wrote {len(keep)} conversations; skipped {len(skipped)} longer than {a.max_context} tokens: {skipped[:20]}")
    else:
        done, nan_rows = to_basalt(a.ref, a.golden_dir, a.txt_dir, a.smoke, a.max_context, only)
        print(f"wrote {len(done)} conv_N.txt files; {nan_rows} reference ids had no Strata value (padding/out of vocab)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
