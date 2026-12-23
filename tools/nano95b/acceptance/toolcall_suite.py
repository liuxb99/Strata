#!/usr/bin/env python3
"""Same-harness tool-calling and speed probe for any OpenAI-compatible endpoint (Strata 8080, a Nano start on
the new Mac, Muse 1.1).  Standard library only.  Read-only toward the model: it sends chat requests and records.

Each case gives tools + a user turn and the call that must come back (name + argument checks).  A case PASSes only
when the reply's tool_calls hold exactly the expected function with arguments that parse as JSON and satisfy every
check.  Text that merely mentions the function is a FAIL (no lenient scoring).

  python3 toolcall_suite.py --base-url http://127.0.0.1:8090/v1 --model nemochonk --label nano-mxfp4 --out nano.jsonl
  python3 toolcall_suite.py --mock     # self-test without a server
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {"name": "run_tests", "description": "Run a test command in the repository",
     "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout_s": {"type": "integer"}}, "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "apply_patch", "description": "Apply a unified diff",
     "parameters": {"type": "object", "properties": {"diff": {"type": "string"}}, "required": ["diff"]}}},
    {"type": "function", "function": {"name": "multiply", "description": "Multiply two integers",
     "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}},
]

CASES = [
    {"id": "mul-17x23", "user": "Use the tool to compute 17 times 23.", "expect": "multiply", "checks": {"a": 17, "b": 23}, "any_order": ["a", "b"]},
    {"id": "read-range", "user": "Open src/geo/helmert.go lines 40 to 80 so we can inspect the FMA comment.", "expect": "read_file",
     "checks": {"path": "src/geo/helmert.go", "start": 40, "end": 80}},
    {"id": "tests-go", "user": "Run the Go unit tests for package ./internal/txn with a 600 second limit.", "expect": "run_tests",
     "checks_contains": {"cmd": ["go test", "./internal/txn"]}, "checks": {"timeout_s": 600}},
    {"id": "no-tool", "user": "In one sentence: what does an idempotent HTTP method mean?", "expect": None},
    {"id": "zh-tests", "user": "請用工具執行 pytest terminal/tests -q，限時 300 秒。", "expect": "run_tests",
     "checks_contains": {"cmd": ["pytest", "terminal/tests"]}, "checks": {"timeout_s": 300}},
]


def judge(case: dict, msg: dict) -> tuple[bool, str]:
    calls = msg.get("tool_calls") or []
    if case["expect"] is None:
        return (not calls, "no call expected" if not calls else f"unexpected call {calls[0].get('function', {}).get('name')}")
    if len(calls) != 1:
        return False, f"{len(calls)} tool calls"
    fn = calls[0].get("function") or {}
    if fn.get("name") != case["expect"]:
        return False, f"called {fn.get('name')}"
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError as e:
        return False, f"arguments not JSON: {e}"
    if not isinstance(args, dict):
        return False, "arguments not an object"
    if "any_order" in case:
        want = sorted(case["checks"][k] for k in case["any_order"])
        got = sorted(args.get(k) for k in case["any_order"])
        if want != got:
            return False, f"args {args}"
    else:
        for k, v in (case.get("checks") or {}).items():
            if args.get(k) != v:
                return False, f"{k}={args.get(k)!r} want {v!r}"
    for k, parts in (case.get("checks_contains") or {}).items():
        s = str(args.get(k) or "")
        if not all(p in s for p in parts):
            return False, f"{k}={s!r} lacks {parts}"
    if "any_order" in case:
        for k, v in (case.get("checks") or {}).items():
            if k not in case["any_order"] and args.get(k) != v:
                return False, f"{k}={args.get(k)!r}"
    return True, "ok"


def call(base: str, model: str, case: dict, key: str | None, temperature: float, timeout: float) -> tuple[dict, dict, float]:
    body = {"model": model, "messages": [{"role": "user", "content": case["user"]}], "tools": TOOLS, "temperature": temperature, "max_tokens": 1024}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"], out, time.time() - t0


def mock_reply(case: dict) -> dict:
    if case["expect"] is None:
        return {"role": "assistant", "content": "It gives the same result however often it is repeated."}
    args = dict(case.get("checks") or {})
    for k, parts in (case.get("checks_contains") or {}).items():
        args[k] = " ".join(parts)
    return {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": case["expect"], "arguments": json.dumps(args)}}]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="model")
    ap.add_argument("--api-key-env")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    import os
    key = os.environ.get(a.api_key_env) if a.api_key_env else None
    rows, ok = [], 0
    for rep in range(a.repeats):
        for case in CASES:
            if a.mock:
                msg, raw, dt = mock_reply(case), {}, 0.0
            else:
                msg, raw, dt = call(a.base_url, a.model, case, key, a.temperature, a.timeout)
            passed, why = judge(case, msg)
            ok += passed
            rows.append({"label": a.label, "case": case["id"], "rep": rep, "pass": passed, "why": why, "seconds": round(dt, 3),
                         "usage": raw.get("usage"), "timings": raw.get("timings")})
    total = len(rows)
    summary = {"label": a.label, "tool_call_accuracy": round(ok / total, 4), "pass": ok, "total": total,
               "verdict": "PASS" if ok == total else "FAIL", "mock": a.mock}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
