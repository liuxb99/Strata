"""Tests for gguf_header_probe.py on synthetic NemoChonk-shaped GGUF headers (no weights, no network)."""
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_header_probe as P  # noqa: E402


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors, pad_data=True):
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, (t, v) in kv.items():
        out += _s(k) + struct.pack("<I", t)
        if t == 8:
            out += _s(v)
        elif t == 4:
            out += struct.pack("<I", v)
        elif t == 9:
            et, items = v
            out += struct.pack("<IQ", et, len(items))
            for it in items:
                out += _s(it) if et == 8 else struct.pack("<i", it)
    off = 0
    for name, dims, gt in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", gt, off)
        off += 256
    with open(path, "wb") as f:
        f.write(out)
        if pad_data:
            f.write(b"\0" * 1024)


def nano_like(expert_type=18, trunk_type=8, out_type=8, blocks=2):
    t = [("token_embd.weight", [3072, 262144], trunk_type), ("output.weight", [3072, 262144], out_type),
         ("output_norm.weight", [3072], 0), ("hc_head_read.weight", [3], 0)]
    # block 0: GDP + MoE, block 1: DSA + dense
    for x in P.ATTN_COMMON + P.GDP_NEEDED:
        t.append((f"blk.0.{x}", [3072, 256], 0 if x.startswith(("ssm_", "hc_", "attn_norm")) else trunk_type))
    for x in P.FFN_COMMON + P.MOE_NEEDED:
        dims = [768, 4096, 512] if "_exps" in x else [3072, 256]
        t.append((f"blk.0.{x}", dims, expert_type if "_exps" in x else (0 if x.startswith(("hc_", "ffn_norm", "exp_", "ffn_pre")) else trunk_type)))
    for x in P.ATTN_COMMON + P.DSA_NEEDED:
        t.append((f"blk.1.{x}", [3072, 256], 0 if ("norm" in x or x.startswith("hc_")) else trunk_type))
    for x in P.FFN_COMMON + P.DENSE_NEEDED:
        t.append((f"blk.1.{x}", [3072, 256], 0 if (x.startswith("hc_") or "norm" in x) else trunk_type))
    kv = {"general.architecture": (8, "nemochonk"), "nemochonk.block_count": (4, blocks), "nemochonk.expert_count": (4, 512),
          "tokenizer.chat_template": (8, "{% for m in messages %}[INST]{{ m.content }}[/INST]{% endfor %}"),
          "tokenizer.ggml.tokens": (9, (8, ["<unk>", "<s>", "</s>"]))}
    return kv, t


class ProbeTest(unittest.TestCase):
    def run_probe(self, kv, t):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            write_gguf(p, kv, t)
            return P.probe(p, first_mib=1)

    def test_supported_iq3xxs_q8_passes(self):
        r = self.run_probe(*nano_like(expert_type=18, trunk_type=8))
        self.assertEqual(r["metal_loader_verdict"], "PASS", r["metal_loader_reasons"])
        self.assertEqual(r["block_kinds"], {"gdp": 1, "dsa": 1, "moe": 1, "dense": 1})
        self.assertIn("IQ3_XXS", r["dtype_histogram"]["experts"])
        self.assertEqual(r["chat_template"]["chars"], 63)

    def test_mxfp4_experts_fail(self):
        r = self.run_probe(*nano_like(expert_type=39))
        self.assertEqual(r["metal_loader_verdict"], "FAIL")
        self.assertIn("MXFP4", r["metal_loader_reasons"][0])

    def test_q5k_q6k_trunk_fail(self):
        r = self.run_probe(*nano_like(expert_type=18, trunk_type=13, out_type=14))
        self.assertEqual(r["metal_loader_verdict"], "FAIL")
        self.assertIn("Q5_K", r["metal_loader_reasons"][0])
        self.assertIn("Q6_K", r["metal_loader_reasons"][0])

    def test_q3k_fails(self):
        r = self.run_probe(*nano_like(expert_type=11))
        self.assertEqual(r["metal_loader_verdict"], "FAIL")

    def test_split_and_missing(self):
        kv, t = nano_like()
        kv["split.count"] = (4, 2)
        t = [x for x in t if x[0] != "blk.0.ssm_beta.weight"]
        r = self.run_probe(kv, t)
        self.assertEqual(r["metal_loader_verdict"], "FAIL")
        self.assertTrue(any("split GGUF" in x for x in r["metal_loader_reasons"]))
        self.assertTrue(any("blk.0.ssm_beta.weight" in x for x in r["metal_loader_reasons"]))

    def test_expert_bytes(self):
        r = self.run_probe(*nano_like(expert_type=18))
        # two expert tensors of 768*4096*512 elements at IQ3_XXS 98 B / 256
        self.assertEqual(r["expert_bytes"], 2 * 768 * 4096 * 512 // 256 * 98)


if __name__ == "__main__":
    unittest.main()
