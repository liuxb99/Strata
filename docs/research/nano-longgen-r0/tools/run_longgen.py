#!/usr/bin/env python3
"""E5 / E9: long-generation matrix against an OpenAI-compatible server, one request at a time.

  run_longgen.py --url http://127.0.0.1:8080 --prompts ../prompts --configs configs.json --out OUT
                 [--seeds 1,2,3] [--min-idle 2] [--only changge_10k] [--dry-run]

For every prompt file x sampling config x seed: wait until at least --min-idle slots are idle (8080 keeps
priority; with the default 2 a run never takes the last free slots), send ONE non-streaming chat request, save
the raw response, the text, the request body (no key) and timing, tokenize prompt and answer with POST /tokenize
(the model does not run) into <run>.ids.json for the golden sweep, then score the text with longgen_eval.py.

Prompt files: UTF-8 text; an optional first line `#meta {"kind":"poem","expect_parts":10,"expect_chars":10000}`.
configs.json: [{"name":"card","temperature":1.0,"top_p":1.0,"min_p":0.005,"max_tokens":16000}, ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longgen_eval  # noqa: E402
from oai_client import Client  # noqa: E402


def read_prompt(p: Path):
    text = p.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("#meta "):
        first, _, text = text.partition("\n")
        meta = json.loads(first[6:])
    return text.strip(), meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key-env", default="STRATA_KEY")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-idle", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cli = Client(a.url, a.key_env)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = json.loads(Path(a.configs).read_text(encoding="utf-8"))
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    summary = []
    for pf in sorted(Path(a.prompts).glob("*.txt")):
        if a.only and pf.stem not in a.only.split(","):
            continue
        prompt, meta = read_prompt(pf)
        messages = [{"role": "user", "content": prompt}]
        for cfg in configs:
            for seed in seeds:
                name = f"{pf.stem}__{cfg['name']}__s{seed}"
                if (out / f"{name}.eval.json").exists():
                    continue
                params = {k: v for k, v in cfg.items() if k != "name" and not k.startswith("_")}
                params["seed"] = seed
                if a.dry_run:
                    print("DRY", name, json.dumps(params, ensure_ascii=False))
                    continue
                cli.wait_idle(a.min_idle)
                st, resp, secs, body = cli.chat(messages, **params)
                rec = {"name": name, "status": st, "seconds": round(secs, 1), "request": body,
                       "when": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                (out / f"{name}.response.json").write_text(json.dumps({**rec, "response": resp}, ensure_ascii=False, indent=1), encoding="utf-8")
                if st != 200:
                    print("FAIL", name, st, str(resp)[:300])
                    continue
                msg = resp["choices"][0]["message"]
                text = msg.get("content") or ""
                (out / f"{name}.txt").write_text(text, encoding="utf-8")
                if msg.get("reasoning_content"):
                    (out / f"{name}.reasoning.txt").write_text(msg["reasoning_content"], encoding="utf-8")
                s1, p_ids = cli.tokenize(messages=messages, **{k: v for k, v in params.items() if k == "reasoning_effort"})
                s2, a_ids = cli.tokenize(prompt=text, parse_special=False)
                if s1 == 200 and s2 == 200:
                    ids = list(p_ids.get("tokens") or p_ids.get("ids") or []) + list(a_ids.get("tokens") or a_ids.get("ids") or [])
                    (out / f"{name}.ids.json").write_text(json.dumps({"ids": ids, "prompt_len": len(p_ids.get("tokens") or p_ids.get("ids") or []),
                                                                       "note": "answer re-tokenized from text: a natural sequence, not necessarily the sampled ids"}), encoding="utf-8")
                ev = longgen_eval.evaluate(text, meta.get("kind", "poem"), meta.get("expect_parts"), meta.get("expect_chars"))
                ev["usage"] = resp.get("usage")
                ev["finish_reason"] = resp["choices"][0].get("finish_reason")
                (out / f"{name}.eval.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
                g = ev["global"]
                summary.append({"run": name, **{k: g.get(k) for k in ("chars_total", "parts", "loop_onset_part", "distinct3_total", "repeated4_rate_total")},
                                "max_copy8": max((r["copy8_rate"] for r in ev["parts"]), default=None), "finish": ev["finish_reason"],
                                "completion_tokens": (resp.get("usage") or {}).get("completion_tokens")})
                print(json.dumps(summary[-1], ensure_ascii=False))
    if summary:
        with open(out / "summary.jsonl", "a", encoding="utf-8") as f:
            for s in summary:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
