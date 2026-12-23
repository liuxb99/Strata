#!/usr/bin/env python3
"""Score Hermes + ONE real-task runs of several models on ONE harness (records are JSONL, one per attempt).

Record fields (all required unless marked optional):
  model, task_id, category (bugfix|feature|refactor|long|ui|web|figure|image|video), attempt (1 = first),
  claimed (PASS|FAIL: what the agent said), hidden_pass (bool: the hidden acceptance tests, run by the harness, not the agent),
  regression_pass (bool: the repository's full suite after the change), tool_calls, tool_calls_valid,
  root_cause (0 wrong | 1 partial | 2 right, blind reviewer), autonomous (bool: no human step),
  minutes (wall time of the attempt), crashed (bool), optional: aesthetic (1..5, blind, image/UI/video tasks only),
  optional: prefill_tps, decode_tps, peak_mem_gib, lanes.
A task is SOLVED only when hidden_pass and regression_pass are both true on the same attempt.  A claimed PASS with a
failing hidden or regression check is a FALSE PASS and is counted, never forgiven.

  python3 score.py runs.jsonl [--baseline qwen4-35b-iq4xs] [--json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

GATES = {  # candidate vs baseline: the candidate may not be worse than this (absolute points / ratios)
    "false_pass_attempts": ("max_abs", 0),            # any false PASS fails acceptance, whatever the baseline did
    "first_fix_rate": ("not_below_baseline_by", 0.05),
    "final_success_rate": ("not_below_baseline_by", 0.0),
    "tool_call_accuracy": ("not_below_baseline_by", 0.01),
    "regression_rate": ("not_above_baseline_by", 0.0),
    "long_task_success_rate": ("not_below_baseline_by", 0.0),
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip() and not x.startswith("#")]


def metrics(rows):
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    tasks = len(by_task)
    solved = lambda r: bool(r["hidden_pass"]) and bool(r["regression_pass"])
    first = sum(1 for t in by_task.values() if any(solved(r) for r in t if r["attempt"] == 1))
    final = sum(1 for t in by_task.values() if any(solved(r) for r in t))
    claimed = [r for r in rows if r["claimed"] == "PASS"]
    false_pass = [r for r in claimed if not solved(r)]
    regress = [r for r in rows if r["hidden_pass"] and not r["regression_pass"]]
    longs = [t for t in by_task.values() if t[0]["category"] == "long" or sum(r["minutes"] for r in t) >= 60]
    hours = sum(r["minutes"] for r in rows) / 60.0
    aest = defaultdict(list)
    for r in rows:
        if r.get("aesthetic") is not None:
            aest[r["category"]].append(r["aesthetic"])
    med = lambda k: statistics.median([r[k] for r in rows if r.get(k) is not None]) if any(r.get(k) is not None for r in rows) else None
    tc = sum(r["tool_calls"] for r in rows)
    return {
        "tasks": tasks, "attempts": len(rows),
        "first_fix_rate": round(first / tasks, 4) if tasks else None,
        "final_success_rate": round(final / tasks, 4) if tasks else None,
        "tool_call_accuracy": round(sum(r["tool_calls_valid"] for r in rows) / tc, 4) if tc else None,
        "root_cause_mean": round(statistics.mean(r["root_cause"] for r in rows), 3) if rows else None,
        "autonomous_rate": round(sum(1 for r in rows if r["autonomous"]) / len(rows), 4) if rows else None,
        "false_pass_attempts": len(false_pass), "false_pass_rate": round(len(false_pass) / len(claimed), 4) if claimed else 0.0,
        "regression_rate": round(len(regress) / len(rows), 4) if rows else None,
        "long_task_success_rate": round(sum(1 for t in longs if any(solved(r) for r in t)) / len(longs), 4) if longs else None,
        "crash_rate": round(sum(1 for r in rows if r.get("crashed")) / len(rows), 4) if rows else None,
        "solved_per_hour": round(final / hours, 3) if hours else None,
        "aesthetic_mean": {k: round(statistics.mean(v), 3) for k, v in sorted(aest.items())},
        "prefill_tps_median": med("prefill_tps"), "decode_tps_median": med("decode_tps"), "peak_mem_gib_median": med("peak_mem_gib"),
    }


def gate(cand, base):
    out = {}
    for k, (kind, tol) in GATES.items():
        c, b = cand.get(k), base.get(k) if base else None
        if c is None:
            out[k] = "NOT_VERIFIED"
        elif kind == "max_abs":
            out[k] = "PASS" if c <= tol else "FAIL"
        elif b is None:
            out[k] = "NOT_VERIFIED"
        elif kind == "not_below_baseline_by":
            out[k] = "PASS" if c >= b - tol else "FAIL"
        else:
            out[k] = "PASS" if c <= b + tol else "FAIL"
    vals = set(out.values())
    out["overall"] = "FAIL" if "FAIL" in vals else ("NOT_VERIFIED" if "NOT_VERIFIED" in vals else "PASS")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline", default="qwen4-35b-iq4xs")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = [r for p in a.runs for r in load(p)]
    models = defaultdict(list)
    for r in rows:
        models[r["model"]].append(r)
    res = {m: metrics(v) for m, v in models.items()}
    base = res.get(a.baseline)
    report = {"baseline": a.baseline, "metrics": res, "gates": {m: gate(v, base) for m, v in res.items() if m != a.baseline}}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
