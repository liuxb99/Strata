#!/usr/bin/env python3
"""fbr_ab.py — R2: judge Reclaim from paired control / treatment runs (pure computation over receipts, no side effects).

One Reclaim run cannot separate its own effect from what the Mac did meanwhile (Spotlight, Time Machine, a program
exiting: on 2026-12-23 strict free rose 6.45 GiB with no reclaim at all).  So the acceptance runs alternate
  control  (POST /mac-memory/reclaim/run with goal "control": same census, plan and samples, nothing released)
  treatment(the same request with goal "h3" or "all")
in the same Strata state, each finalized (POST /mac-memory/reclaim/finalize) at T3_300, and this tool takes the
difference of their settled releases pair by pair (serve/server_parts/reclaim_verdict.py ab()).  REAL_RELEASE needs at
least two pairs and every pair above zero.
Usage: python3 -I fbr_ab.py --pair CONTROL.jsonl TREATMENT.jsonl --pair CONTROL.jsonl TREATMENT.jsonl [--phase T3_300]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server_parts"))
import reclaim_verdict  # noqa: E402


def final_verdict(path, phase):
    found = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                x = json.loads(line)
                if x.get("type") == "verdict" and x.get("phase") == phase:
                    found = x
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, action="append", metavar=("CONTROL", "TREATMENT"), required=True)
    ap.add_argument("--phase", default="T3_300", choices=("T3_60", "T3_300"))
    a = ap.parse_args(argv)
    pairs = [(final_verdict(c, a.phase), final_verdict(t, a.phase)) for c, t in a.pair]
    out = reclaim_verdict.ab(pairs)
    out["phase"] = a.phase
    out["pairs"] = [{"control": os.path.basename(c), "treatment": os.path.basename(t)} for c, t in a.pair]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["verdict"] == "REAL_RELEASE" else 1


if __name__ == "__main__":
    sys.exit(main())
