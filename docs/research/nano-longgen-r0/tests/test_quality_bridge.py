"""Bridge test with a synthetic reference: a test model identical to the reference must score KLD ~0 and top-1 100 %
through Basalt's own unmodified score.py; a perturbed one must score worse.  Skipped when BASALT_QS (path to Basalt's
tools/quality_suite) is not set.  Synthetic data only: this checks the plumbing, not the model."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import strata_quality_bridge as B  # noqa: E402

V = 262144
QS = os.environ.get("BASALT_QS")


def logits_for(rng, n, noise=0.0):
    hot = rng.integers(0, V, size=(n, 300))
    out = []
    for i in range(n):
        l = np.full(V, -40.0, np.float32)
        l[hot[i]] = rng.normal(0, 4, 300).astype(np.float32)
        if noise:
            l[hot[i]] += rng.normal(0, noise, 300).astype(np.float32)
        out.append(l)
    return out


def build(tmp, noise):
    rng = np.random.default_rng(7)
    convs = [40, 30, 50]
    toks, roles, conv_off, row_off, tids, tlp, left = [], [], [0], [0], [], [], []
    logits = []
    for n in convs:
        L = logits_for(rng, n)
        logits.append(L)
        seq = []
        for i in range(n):
            seq.append(int(np.argmax(L[i - 1])) if i else 1)
        toks += seq
        roles += [0] + [1] * (n - 1)
        conv_off.append(conv_off[-1] + n)
    # rows: position i -> distribution over token i+1, only inside a conversation
    for c, n in enumerate(convs):
        for i in range(n):
            if i < n - 1:
                l = logits[c][i].astype(np.float64)
                lp = l - (l.max() + np.log(np.exp(l - l.max()).sum()))
                order = np.argsort(-lp)
                cum = np.cumsum(np.exp(lp[order]))
                k = min(256, int(np.searchsorted(cum, 1 - 1e-6) + 1))
                tids += order[:k].tolist(); tlp += lp[order[:k]].tolist(); left.append(max(0.0, 1 - cum[k - 1]))
                row_off.append(row_off[-1] + k)
            else:
                left.append(0.0); row_off.append(row_off[-1])
    from safetensors.numpy import save_file
    ref = tmp / "ref.safetensors"
    save_file({"tokens": np.array(toks, np.int32), "roles": np.array(roles, np.uint8), "conv_off": np.array(conv_off, np.int64),
               "row_off": np.array(row_off, np.int64), "topk_ids": np.array(tids, np.int32), "topk_lp": np.array(tlp, np.float32),
               "leftover": np.array(left, np.float32)}, str(ref))
    keep, _ = B.make_inputs(ref, tmp / "in")
    assert keep == [0, 1, 2]
    # emulate the engine's golden k256 output from the (optionally perturbed) model logits
    gold = tmp / f"gold{noise}"
    gold.mkdir()
    rng2 = np.random.default_rng(99)
    for c, n in enumerate(convs):
        raw = (tmp / "in" / f"conv_{c}.tids.bin").read_bytes()
        nn = struct.unpack_from("<i", raw)[0]
        teach = np.frombuffer(raw, "<i4", nn * 256, 4 + 4 * nn).reshape(nn, 256)
        rec = np.zeros(nn, B.REC256)
        for i in range(nn):
            l = logits[c][i].copy()
            if noise:
                l = l + rng2.normal(0, noise, V).astype(np.float32) * (l > -39)
            m = l.max()
            rec[i]["lse"] = m + np.log(np.exp((l - m).astype(np.float64)).sum())
            top = np.argsort(-l)[:64]
            rec[i]["ids"] = top; rec[i]["vals"] = l[top]
            rec[i]["at"] = np.where(teach[i] >= 0, l[np.clip(teach[i], 0, V - 1)], np.nan)
        with open(gold / f"conv_{c}.k256.bin", "wb") as f:
            f.write(struct.pack("<i", nn)); f.write(rec.tobytes())
    done, nan_rows = B.to_basalt(ref, gold, tmp / f"txt{noise}")
    assert done == [0, 1, 2]
    return ref


@pytest.mark.skipif(not QS, reason="set BASALT_QS to Basalt's tools/quality_suite to run Basalt's score.py")
def test_bridge_scores_with_basalt(tmp_path):
    out = {}
    for noise in (0.0, 0.5):
        ref = build(tmp_path, noise)
        js = tmp_path / f"s{noise}.json"
        files = sorted(str(p) for p in (tmp_path / f"txt{noise}").glob("conv_*.txt"))
        r = subprocess.run([sys.executable, str(Path(QS) / "score.py"), str(ref), "--basalt", *files, "--boot", "200", "--json", str(js)],
                           cwd=QS, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out[noise] = json.loads(js.read_text())["single"]["stats"]
    assert out[0.0]["KLD"][0] < 1e-5 and out[0.0]["top1"][0] == 1.0
    assert out[0.5]["KLD"][0] > 1e-3 and out[0.5]["top1"][0] < 1.0


def test_smoke_rule_matches_basalt_doc():
    off = np.cumsum([0] + [100] * 45 + [6000] + [100] * 10)
    assert B.smoke_convs(off) == [0, 20, 40]
