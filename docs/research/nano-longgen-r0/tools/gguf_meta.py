#!/usr/bin/env python3
"""E0-meta: list a GGUF file's metadata and tensor types from its header only (reads no tensor data).  READ-ONLY.

  gguf_meta.py SHARD1.gguf [SHARD2.gguf ...] [--json out.json]

Prints every metadata key (long arrays shortened), and a table of tensor types by role (routed experts, attention,
GDP, shared/dense FFN, indexer, head, embedding) with parameter counts and bytes, so the trunk's precision is known.
"""
from __future__ import annotations

import argparse
import collections
import json
import struct
import sys

GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# bytes per block, values per block
GGML_SIZE = {"F32": (4, 1), "F16": (2, 1), "BF16": (2, 1), "Q4_0": (18, 32), "Q4_1": (20, 32), "Q5_0": (22, 32), "Q5_1": (24, 32),
             "Q8_0": (34, 32), "Q2_K": (84, 256), "Q3_K": (110, 256), "Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256),
             "IQ2_XXS": (66, 256), "IQ2_XS": (74, 256), "IQ2_S": (82, 256), "IQ3_XXS": (98, 256), "IQ3_S": (110, 256),
             "IQ4_NL": (18, 32), "IQ4_XS": (136, 256), "IQ1_S": (50, 256), "IQ1_M": (56, 256), "MXFP4": (17, 32)}


class R:
    def __init__(self, f):
        self.f = f

    def u(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack("<" + fmt, self.f.read(n))[0]

    def s(self):
        return self.f.read(self.u("Q")).decode("utf-8", "replace")

    def val(self, t):
        scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in scal:
            return self.u(scal[t])
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u("I"), self.u("Q")
            vals = [self.val(et) for _ in range(n)]
            return vals
        raise ValueError(f"unknown GGUF value type {t}")


def role(name):
    n = name.lower()
    if "exps" in n or ".experts." in n:
        return "routed_experts"
    if "indexer" in n:
        return "indexer"
    if any(k in n for k in ("attn_q", "attn_k", "attn_v", "attn_output", "wq.", "wk.", "wv.", "wo.")):
        return "attention"
    if "ssm" in n or "gdp" in n or "delta" in n:
        return "gdp"
    if "shexp" in n or "shared" in n:
        return "shared_expert"
    if "ffn" in n:
        return "dense_ffn_or_router"
    if "output" in n and "blk" not in n:
        return "head"
    if "token_embd" in n or "tok_embeddings" in n:
        return "embedding"
    return "other"


def read(path):
    with open(path, "rb") as f:
        r = R(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        ver, nt, nkv = r.u("I"), r.u("Q"), r.u("Q")
        meta = {}
        for _ in range(nkv):
            k = r.s()
            v = r.val(r.u("I"))
            meta[k] = v if not (isinstance(v, list) and len(v) > 16) else {"array_len": len(v), "head": v[:8]}
        tensors = []
        for _ in range(nt):
            name = r.s()
            dims = [r.u("Q") for _ in range(r.u("I"))]
            t = r.u("I")
            r.u("Q")
            tensors.append((name, dims, GGML_TYPES.get(t, f"type{t}")))
    return ver, meta, tensors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = {"files": {}, "by_role": {}}
    agg = collections.defaultdict(lambda: collections.Counter())
    params = collections.defaultdict(lambda: collections.Counter())
    for p in a.files:
        ver, meta, tensors = read(p)
        out["files"][p] = {"version": ver, "metadata": meta, "tensors": len(tensors)}
        for name, dims, t in tensors:
            n = 1
            for d in dims:
                n *= d
            agg[role(name)][t] += 1
            params[role(name)][t] += n
    for rl in agg:
        out["by_role"][rl] = {t: {"tensors": agg[rl][t], "params": params[rl][t],
                                  "bytes": (params[rl][t] // GGML_SIZE[t][1] * GGML_SIZE[t][0]) if t in GGML_SIZE else None}
                              for t in agg[rl]}
    text = json.dumps(out, ensure_ascii=False, indent=1, default=str)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
