"""Unit tests for the R0 analysis tools.  Synthetic inputs only: they check the TOOLS, not the model.

  python -m pytest -q docs/research/nano-longgen-r0/tests
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import golden_compare  # noqa: E402
import golden_io  # noqa: E402
import longgen_eval  # noqa: E402
import trace_diff  # noqa: E402

POOL = ("春江花月夜山河雲雨風霜星漢天地日月長歌行人生何處歸去來兮青山綠水白鶴黃沙金戈鐵馬秋聲寒鴉孤城"
        "落日大漠長煙古道西風瘦馬斷腸天涯明月關山萬里征人未還英雄豪傑千秋功業浮雲流水桃李芳菲柳絮飛花")


def fake_records(n, seed=0, perturb_from=None, scale=0.5):
    rng = np.random.default_rng(seed)
    recs = np.zeros(n, dtype=golden_io.REC)
    for i in range(n):
        logits = rng.normal(0, 3, 512).astype(np.float32)
        ids = np.argsort(-logits)[:64]
        recs[i]["ids"] = ids
        recs[i]["vals"] = logits[ids]
        m = logits.max()
        recs[i]["lse"] = m + np.log(np.exp(logits.astype(np.float64) - m).sum() + (262144 - 512) * np.exp(-20 - m))
        recs[i]["at"] = logits[ids]
    if perturb_from is not None:
        out = recs.copy()
        for i in range(perturb_from, n):
            out[i]["vals"] = out[i]["vals"] + rng.normal(0, scale, 64).astype(np.float32)
            out[i]["at"] = out[i]["vals"]
        return recs, out
    return recs, recs.copy()


def test_golden_io_roundtrip(tmp_path):
    seq = list(range(100, 150))
    golden_io.write_tids(tmp_path / "a.tids.bin", seq)
    s, t = golden_io.read_tids(tmp_path / "a.tids.bin")
    assert s.tolist() == seq and t.shape == (50, 64) and t[0, 63] == 63
    recs, _ = fake_records(10)
    golden_io.write_out(tmp_path / "a.bin", recs)
    back = golden_io.read_out(tmp_path / "a.bin")
    assert back.tobytes() == recs.tobytes()


def test_compare_identical():
    a, b = fake_records(64)
    out, _ = golden_compare.compare(a, b, True)
    assert out["bitwise_identical_file"] is True
    assert out["first_record_diff"] is None and out["first_top1_diff"] is None
    assert abs(out["kl_max"]) < 1e-9


def test_compare_finds_first_divergence_after_dsa_boundary():
    a, b = fake_records(2100, perturb_from=2050, scale=1.0)
    out, per = golden_compare.compare(a, b, True)
    assert out["first_record_diff"] == 2050
    assert out["first_kl_above"]["0.0001"] == 2050
    assert out["kl_max"] > 1e-3
    assert out["dsa_boundary_2040_2056"]["rec_equal"] == 10   # 2040..2049 equal, 2050..2055 differ
    assert out["buckets"][-1]["from"] == 2048


def test_trace_diff(tmp_path):
    T, B = 8, 40
    rng = np.random.default_rng(1)
    a = rng.normal(size=(2 * B, T * 3 * 3072)).astype("<f4")
    b = a.copy()
    b[45, 3 * 3072 + 7] += 1e-3          # call 1, block 5, row 1, stream 0, dim 7
    (tmp_path / "a.trace").write_bytes(a.tobytes())
    (tmp_path / "b.trace").write_bytes(b.tobytes())
    out = trace_diff.diff(tmp_path / "a.trace", tmp_path / "b.trace", T, B)
    fd = out["first_diff"]
    assert (fd["record"], fd["call"], fd["block"], fd["row"], fd["stream"], fd["dim"]) == (45, 1, 5, 1, 0, 7)
    assert out["records"] == 2 * B


def _poem(parts, seed, copy_from=None):
    rng = random.Random(seed)
    lines = []
    first = None
    for p in range(parts):
        lines.append(f"其{'一二三四五六七八九十'[p]}")
        if copy_from is not None and p >= copy_from and first is not None:
            lines.extend(first)
            continue
        body = []
        for _ in range(20):
            a = "".join(rng.choice(POOL) for _ in range(7))
            b = "".join(rng.choice(POOL) for _ in range(7))
            body.append(f"{a}，{b}。")
        if copy_from is not None and p == copy_from - 1:
            first = body
        lines.extend(body)
    return "\n".join(lines)


def test_longgen_eval_healthy_vs_copying():
    good = longgen_eval.evaluate(_poem(10, 3), "poem", 10, 10000)
    bad = longgen_eval.evaluate(_poem(10, 3, copy_from=4), "poem", 10, 10000)
    assert good["global"]["split"] == "headings" and good["global"]["parts"] == 10
    assert good["global"]["parts_match"] is True
    assert max(r["copy8_rate"] for r in good["parts"]) < 0.05
    assert all(r["copy8_rate"] > 0.95 for r in bad["parts"][4:])
    assert all(r["dup_sentence_from_earlier"] == 1.0 for r in bad["parts"][4:])
    assert bad["global"]["loop_onset_part"] == 6        # third occurrence of part 4's text is in part 6
    assert good["global"]["loop_onset_total"] is None
    assert good["parts"][0]["couplet_equal_len"] == 1.0


def test_longgen_eval_code_mode():
    code = "def f(x):\n    return x * 2 + 1\n" * 30
    res = longgen_eval.evaluate(code, "code", 1)
    assert res["parts"][0]["dup_line_rate"] > 0.9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _gguf_bytes():
    import struct as st

    def s(x):
        b = x.encode()
        return st.pack("<Q", len(b)) + b
    out = b"GGUF" + st.pack("<IQQ", 3, 2, 3)
    out += s("general.architecture") + st.pack("<I", 8) + s("nemochonk")
    out += s("nemochonk.block_count") + st.pack("<I", 4) + st.pack("<I", 41)
    out += s("nemochonk.ssm.decay_lower_bound") + st.pack("<I", 6) + st.pack("<f", -20.0)
    out += s("blk.0.ffn_up_exps.weight") + st.pack("<I", 3) + st.pack("<QQQ", 768, 4096, 512) + st.pack("<I", 39) + st.pack("<Q", 0)
    out += s("blk.3.attn_q.weight") + st.pack("<I", 2) + st.pack("<QQ", 3072, 4096) + st.pack("<I", 8) + st.pack("<Q", 0)
    return out


def test_gguf_meta(tmp_path):
    import gguf_meta
    p = tmp_path / "x.gguf"
    p.write_bytes(_gguf_bytes())
    ver, meta, tensors = gguf_meta.read(p)
    assert ver == 3 and meta["nemochonk.block_count"] == 41
    assert abs(meta["nemochonk.ssm.decay_lower_bound"] + 20.0) < 1e-6
    assert tensors[0][2] == "MXFP4" and gguf_meta.role(tensors[0][0]) == "routed_experts"
    assert tensors[1][2] == "Q8_0" and gguf_meta.role(tensors[1][0]) == "attention"
