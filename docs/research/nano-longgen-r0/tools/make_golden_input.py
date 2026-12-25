#!/usr/bin/env python3
"""Build a teacher-forced golden input (<id>.tids.bin) from token ids.

  make_golden_input.py --ids ids.json --out DIR/ID.tids.bin [--teacher-from REF_OUT.bin] [--truncate N]

ids.json: {"ids": [int, ...]} or a plain JSON list.  Obtain the ids WITHOUT running the model:
  * prompt:   POST http://127.0.0.1:<port>/tokenize {"messages": [...]}  (the exact prompt the chat route would read)
  * response: POST /tokenize {"prompt": "<generated text>", "parse_special": false}, appended after the prompt ids
The teacher ids default to 0..63 (pass 1, the reference run).  For every other configuration pass the reference
run's own output with --teacher-from so that golden_compare.py can compute KL on the reference's top-64.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_io import read_out, write_tids  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-from")
    ap.add_argument("--truncate", type=int, default=0, help="keep only the first N ids (0: all)")
    a = ap.parse_args(argv)
    data = json.loads(Path(a.ids).read_text(encoding="utf-8"))
    ids = data["ids"] if isinstance(data, dict) else data
    ids = [int(x) for x in ids]
    if a.truncate:
        ids = ids[: a.truncate]
    if not ids or any(i < 0 or i >= 262144 for i in ids):
        raise SystemExit("ids must be a non-empty list of token ids in [0, 262144)")
    teacher = None
    if a.teacher_from:
        ref = read_out(a.teacher_from)
        if ref.size < len(ids):
            raise SystemExit(f"reference has {ref.size} positions, need {len(ids)}")
        teacher = ref["ids"][: len(ids)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_tids(a.out, ids, teacher)
    print(json.dumps({"out": a.out, "n": len(ids), "teacher": a.teacher_from or "0..63"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
