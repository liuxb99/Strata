#!/usr/bin/env python3
"""Read ONLY the header of a NemoChonk GGUF (local file or https URL via HTTP Range) and judge it
against the upstream Strata Metal engine's GGUF loader.

No weights are downloaded: the header (KV metadata + tensor directory) is read in growing ranges
(default first 8 MiB, doubling up to --max-header-mib).  Standard library only.

What it reports (JSON):
  * GGUF version, split.count / split.no (the Metal engine maps ONE file: a split GGUF must be
    merged with `llama-gguf-split --merge` first),
  * every scalar KV (arrays summarised: type, length; chat_template as length + sha256 + first lines),
  * tensor count, dtype histogram (count, bytes) split into routed experts (*_exps) and trunk,
  * Metal verdict: the dtypes the Metal loader accepts are copied from
    Niko1221/Strata engine/src/nemochonk/pack/metal/nc_engine.mm gguf_type_to_metal_code()
    at upstream main 112694e6 (2026-12-23).  ANY tensor outside that set makes the loader fail
    ("unsupported gguf dtype"), and every tensor name the loader looks up must exist.

Usage:
  python3 -I gguf_header_probe.py https://huggingface.co/<repo>/resolve/main/<file>.gguf [--out x.json]
  python3 -I gguf_header_probe.py /path/to/file.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request

GGML_TYPES = {  # id: (name, block_bytes, block_elems)
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 6: ("Q5_0", 22, 32),
    7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32), 10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256),
    12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256),
    16: ("IQ2_XXS", 66, 256), 17: ("IQ2_XS", 74, 256), 18: ("IQ3_XXS", 98, 256), 19: ("IQ1_S", 50, 256),
    20: ("IQ4_NL", 18, 32), 21: ("IQ3_S", 110, 256), 22: ("IQ2_S", 82, 256), 23: ("IQ4_XS", 136, 256),
    24: ("I8", 1, 1), 25: ("I16", 2, 1), 26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1),
    29: ("IQ1_M", 56, 256), 30: ("BF16", 2, 1), 34: ("TQ1_0", 54, 256), 35: ("TQ2_0", 66, 256), 39: ("MXFP4", 17, 32),
}
#: nc_engine.mm gguf_type_to_metal_code() @ Niko1221/Strata 112694e6: F32 Q8_0 Q4_K IQ2_XXS IQ2_XS IQ3_XXS IQ3_S IQ2_S IQ4_XS IQ1_M BF16
METAL_GGUF_TYPES = {0, 8, 12, 16, 17, 18, 21, 22, 23, 29, 30}
UPSTREAM_REF = "Niko1221/Strata@112694e6c55b9e6c5e336adc613824d309e39396 engine/src/nemochonk/pack/metal/nc_engine.mm"
GLOBAL_NEEDED = ("token_embd.weight", "output.weight", "output_norm.weight", "hc_head_read.weight")
ATTN_COMMON = ("attn_norm.weight", "hc_attn_read.weight", "hc_attn_write.weight", "hc_attn_mix.weight")
GDP_NEEDED = ("ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight", "attn_output.weight", "ssm_conv1d.weight", "attn_q.weight",
              "attn_k.weight", "attn_v.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight")
DSA_NEEDED = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "indexer.q_norm.weight", "indexer.q_norm.bias",
              "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.proj.weight")
FFN_COMMON = ("ffn_norm.weight", "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight")
DENSE_NEEDED = ("ffn_up.weight", "ffn_down.weight")
MOE_NEEDED = ("ffn_up_exps.weight", "ffn_down_exps.weight", "hc_moe_read.weight", "ffn_pre_exp_norm.weight", "ffn_gate_inp.weight",
              "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")


class Source:
    def __init__(self, where: str, first: int):
        self.where, self.buf, self.total = where, b"", None
        self.remote = where.startswith("http://") or where.startswith("https://")
        self.fetch(first)

    def fetch(self, n: int) -> None:
        if self.remote:
            req = urllib.request.Request(self.where, headers={"Range": f"bytes=0-{n - 1}", "User-Agent": "gguf-header-probe/1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status}")
                cr = r.headers.get("Content-Range") or ""
                if "/" in cr:
                    self.total = int(cr.rsplit("/", 1)[1])
                if r.status == 200:      # server ignored Range: never stream a whole weight file
                    self.buf = r.read(n)
                    return
                self.buf = r.read()
        else:
            self.total = os.path.getsize(self.where)
            with open(self.where, "rb") as f:
                self.buf = f.read(n)


class NeedMore(Exception):
    pass


class Reader:
    def __init__(self, buf: bytes):
        self.b, self.p = buf, 0

    def take(self, n: int) -> bytes:
        if self.p + n > len(self.b):
            raise NeedMore()
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def s(self): return self.take(self.u64()).decode("utf-8", "replace")

    SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
              10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}

    def val(self, t: int, keep_array: bool):
        if t in self.SCALAR:
            fmt, n = self.SCALAR[t]
            return struct.unpack(fmt, self.take(n))[0]
        if t == 8:
            return self.s()
        if t == 9:
            et, cnt = self.u32(), self.u64()
            if et in self.SCALAR and not keep_array:
                self.take(self.SCALAR[et][1] * cnt)
                return {"array_of": et, "len": cnt}
            items = [self.val(et, False) for _ in range(cnt)]
            return items if keep_array else {"array_of": et, "len": cnt}
        raise ValueError(f"unknown GGUF value type {t}")


def parse(buf: bytes) -> dict:
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file (magic)")
    ver = r.u32()
    ntens, nkv = r.u64(), r.u64()
    kv = {}
    for _ in range(nkv):
        k = r.s()
        t = r.u32()
        kv[k] = r.val(t, keep_array=k in ("tokenizer.chat_templates",))
    tensors = []
    for _ in range(ntens):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        gt = r.u32()
        off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": gt, "offset": off})
    return {"version": ver, "kv": kv, "tensors": tensors, "header_bytes": r.p}


def tensor_bytes(t: dict) -> int:
    name, bb, be = GGML_TYPES.get(t["type"], ("?", 0, 1))
    n = 1
    for d in t["dims"]:
        n *= d
    return (n // be) * bb


def judge(info: dict) -> dict:
    kv, tensors = info["kv"], info["tensors"]
    names = {t["name"] for t in tensors}
    hist: dict = {}
    for t in tensors:
        part = "experts" if "_exps." in t["name"] else "trunk"
        tn = GGML_TYPES.get(t["type"], (f"type{t['type']}",))[0]
        h = hist.setdefault(part, {}).setdefault(tn, {"count": 0, "bytes": 0})
        h["count"] += 1
        h["bytes"] += tensor_bytes(t)
    bad = sorted({(GGML_TYPES.get(t["type"], (f"type{t['type']}",))[0]) for t in tensors if t["type"] not in METAL_GGUF_TYPES})
    bad_examples = [t["name"] for t in tensors if t["type"] not in METAL_GGUF_TYPES][:12]
    nblk = int(kv.get("nemochonk.block_count", 40) or 40)
    missing = [n for n in GLOBAL_NEEDED if n not in names]
    kinds = {"gdp": 0, "dsa": 0, "moe": 0, "dense": 0}
    for b in range(nblk):
        bp = f"blk.{b}."
        has = lambda x: (bp + x) in names
        if has("attn_norm.weight"):
            need = ATTN_COMMON + (GDP_NEEDED if has("ssm_a.weight") else DSA_NEEDED)
            kinds["gdp" if has("ssm_a.weight") else "dsa"] += 1
            missing += [bp + x for x in need if not has(x)]
        if has("ffn_norm.weight"):
            if has("ffn_up.weight"):
                need = FFN_COMMON + DENSE_NEEDED
                kinds["dense"] += 1
            else:
                need = FFN_COMMON + MOE_NEEDED
                kinds["moe"] += 1
            missing += [bp + x for x in need if not has(x)]
    split = int(kv.get("split.count", 1) or 1)
    ct = kv.get("tokenizer.chat_template")
    exp_b = sum(v["bytes"] for v in hist.get("experts", {}).values())
    trk_b = sum(v["bytes"] for v in hist.get("trunk", {}).values())
    verdict = "PASS" if not bad and not missing and split == 1 else "FAIL"
    reasons = []
    if bad:
        reasons.append(f"dtypes the Metal loader rejects: {', '.join(bad)} (e.g. {', '.join(bad_examples[:4])})")
    if missing:
        reasons.append(f"{len(missing)} tensor names the Metal loader looks up are absent (first: {missing[:4]})")
    if split != 1:
        reasons.append(f"split GGUF (split.count={split}): the Metal engine mmaps one file; merge with llama-gguf-split --merge first")
    return {
        "metal_loader_verdict": verdict, "metal_loader_reasons": reasons, "metal_reference": UPSTREAM_REF,
        "architecture": kv.get("general.architecture"), "block_count": nblk, "block_kinds": kinds,
        "expert_count": kv.get("nemochonk.expert_count"), "split_count": split, "split_no": kv.get("split.no"),
        "file_type": kv.get("general.file_type"), "quant_version": kv.get("general.quantization_version"),
        "tensor_count": len(tensors), "dtype_histogram": hist,
        "expert_bytes": exp_b, "trunk_bytes": trk_b, "expert_gib": round(exp_b / 2**30, 3), "trunk_gib": round(trk_b / 2**30, 3),
        "chat_template": ({"chars": len(ct), "sha256": hashlib.sha256(ct.encode()).hexdigest(), "head": ct[:400]} if isinstance(ct, str) else None),
        "tokenizer_model": kv.get("tokenizer.ggml.model"), "tokenizer_pre": kv.get("tokenizer.ggml.pre"),
        "nextn_or_mtp_tensors": sorted(n for n in names if "nextn" in n or "mtp" in n)[:20],
        "vision_tensors": sorted(n for n in names if n.startswith(("v.", "mm.")))[:10],
    }


def scalar_kv(kv: dict) -> dict:
    out = {}
    for k, v in kv.items():
        if k == "tokenizer.chat_template":
            continue
        out[k] = v if not isinstance(v, (bytes,)) else repr(v)
    return out


def probe(where: str, first_mib: int = 8, max_mib: int = 256) -> dict:
    n = first_mib << 20
    while True:
        src = Source(where, n)
        try:
            info = parse(src.buf)
            break
        except NeedMore:
            if n >= (max_mib << 20) or (src.total is not None and n >= src.total):
                raise RuntimeError(f"header larger than {max_mib} MiB")
            n *= 2
    res = judge(info)
    res.update({"source": where, "file_bytes": src.total, "gguf_version": info["version"], "header_bytes_read": len(src.buf),
                "header_bytes": info["header_bytes"], "kv": scalar_kv(info["kv"])})
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("where", nargs="+", help="local .gguf path or https URL (HTTP Range is used)")
    ap.add_argument("--first-mib", type=int, default=8)
    ap.add_argument("--max-header-mib", type=int, default=256)
    ap.add_argument("--out", help="write JSON here")
    a = ap.parse_args(argv)
    results = [probe(w, a.first_mib, a.max_header_mib) for w in a.where]
    text = json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False, default=str)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0 if all(r["metal_loader_verdict"] == "PASS" for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
