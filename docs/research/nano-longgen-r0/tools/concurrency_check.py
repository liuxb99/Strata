#!/usr/bin/env python3
"""E7: does running four requests at once change any answer?  (single vs four concurrent, same seeds)

  concurrency_check.py --url http://127.0.0.1:8080 --prompts ../prompts --out OUT [--max-tokens 1024] [--rounds 2]

Arms, each for greedy (temperature 0: the DMTP5 path) and for the card sampling with a fixed seed
(temperature 1.0, top_p 1.0, min_p 0.005: the plain sampled path):
  S  each prompt alone, one after another                          (needs all 4 slots idle)
  P4 the four different prompts at the same time                   (cross-slot isolation)
  R4 the SAME prompt four times at the same time                   (shared Q8 head cohort, scheduling)
Every answer is compared byte for byte with its S answer; the first differing character is reported.  Expected
from the engine contract (independent slots, per-slot RNG, no device row batching): identical.  Any difference is
a finding; with --rounds 2 the S arm is repeated to separate run-to-run non-determinism from concurrency.

It starts only when all four slots are idle and waits between arms; it is ordinary client traffic of at most four
requests of --max-tokens each.  Use it on 8080 only when nobody is working (or on an isolated 4-slot research port).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oai_client import Client  # noqa: E402
from run_longgen import read_prompt  # noqa: E402

SAMPLINGS = {"greedy": {"temperature": 0.0}, "card_seeded": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "seed": 1234}}


def first_diff(a: str, b: str):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)


def run_parallel(cli, jobs):
    res = [None] * len(jobs)

    def go(i, msgs, params):
        st, d, secs, _ = cli.chat(msgs, **params)
        res[i] = {"status": st, "seconds": round(secs, 1),
                  "text": d["choices"][0]["message"].get("content", "") if st == 200 else None,
                  "usage": d.get("usage") if isinstance(d, dict) else None, "error": None if st == 200 else str(d)[:500]}
    th = [threading.Thread(target=go, args=(i, m, p)) for i, (m, p) in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key-env", default="STRATA_KEY")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args(argv)
    cli = Client(a.url, a.key_env)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.prompts).glob("*.txt"))[:4]
    if len(files) < 4:
        raise SystemExit("need four prompt files")
    msgs = [[{"role": "user", "content": read_prompt(f)[0]}] for f in files]
    report = {"prompts": [f.stem for f in files], "max_tokens": a.max_tokens, "arms": {}}
    for sname, sp in SAMPLINGS.items():
        params = {**sp, "max_tokens": a.max_tokens}
        solo = []
        for r in range(a.rounds):
            cli.wait_idle(4)
            solo.append([run_parallel(cli, [(m, params)])[0] for m in msgs])
        cli.wait_idle(4)
        p4 = run_parallel(cli, [(m, params) for m in msgs])
        cli.wait_idle(4)
        r4 = run_parallel(cli, [(msgs[0], params)] * 4)
        base = [x["text"] for x in solo[0]]
        arm = {"S_repeat_identical": [solo[0][i]["text"] == solo[-1][i]["text"] for i in range(4)],
               "S_repeat_first_diff": [first_diff(solo[0][i]["text"] or "", solo[-1][i]["text"] or "") for i in range(4)],
               "P4_identical": [p4[i]["text"] == base[i] for i in range(4)],
               "P4_first_diff": [first_diff(base[i] or "", p4[i]["text"] or "") for i in range(4)],
               "R4_identical": [x["text"] == base[0] for x in r4],
               "R4_first_diff": [first_diff(base[0] or "", x["text"] or "") for x in r4],
               "statuses": {"S": [[x["status"] for x in s] for s in solo], "P4": [x["status"] for x in p4], "R4": [x["status"] for x in r4]}}
        report["arms"][sname] = arm
        (out / f"raw_{sname}.json").write_text(json.dumps({"solo": solo, "P4": p4, "R4": r4}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(sname, json.dumps(arm))
    (out / "concurrency_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
