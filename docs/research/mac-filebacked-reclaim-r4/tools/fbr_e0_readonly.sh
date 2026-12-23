#!/bin/bash
# fbr_e0_readonly.sh — E0: the whole read-only bundle. Changes no memory state, sends no signal, needs no sudo.
# Usage: fbr_e0_readonly.sh OUTDIR [scan dirs...]
#   Pass the directories that hold large files (models, checkpoints, videos, Draw Things, Downloads), e.g.
#   fbr_e0_readonly.sh ~/fbr-e0 ~/models ~/Library/Containers/com.liuliu.draw-things ~/Movies ~/Downloads
set -eu
OUT=${1:?outdir}; shift; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); cd "$(dirname "$0")"
[ "$(id -u)" = 0 ] && { echo "do not run as root"; exit 2; }
clang -O2 -Wall -o "$OUT/fbr_census" fbr_census.c
uname -a > "$OUT/uname.txt"; sw_vers > "$OUT/sw_vers.txt" 2>/dev/null || true
/usr/sbin/sysctl vm.page_pageable_external_count vm.vm_page_external_count kern.memorystatus_vm_pressure_level vm.swapusage hw.memsize > "$OUT/sysctl.txt" 2>&1 || true
./strata_probe.sh > "$OUT/strata_before.jsonl"
./fbr_sample.sh 60 > "$OUT/sample_60s.csv" &
SP=$!
args=(); for d in "$@"; do args+=(--scan "$d"); done
"$OUT/fbr_census" "${args[@]}" --min-mib 1 --budget-s 180 > "$OUT/census.jsonl"
wait $SP
./strata_probe.sh > "$OUT/strata_after.jsonl"
if [ -f fbr_protect.json ]; then
  python3 fbr_plan.py "$OUT/census.jsonl" --protect fbr_protect.json --plan-out "$OUT/plan.tsv" --summary-out "$OUT/plan_summary.json" > /dev/null
fi
# Shareable summary: no file paths, only class totals + top 30 files by resident size with paths hashed.
python3 - "$OUT" <<'PY'
import hashlib, json, sys, os
out = sys.argv[1]; rows = [json.loads(l) for l in open(os.path.join(out, "census.jsonl")) if l.strip()]
files = sorted([r for r in rows if r["type"] == "file"], key=lambda r: -r["resident_bytes"])
G = 1 << 30
top = [{"path_sha12": hashlib.sha256(r["path"].encode()).hexdigest()[:12], "ext": os.path.splitext(r["path"])[1][:12],
        "resident_gib": round(r["resident_bytes"] / G, 3), "size_gib": round(r["size"] / G, 3),
        "modified_gib": round(r["modified_bytes"] / G, 3), "mapped": r["mapped"], "write_open": r["write_open"],
        "users": sorted({u["name"] for u in r["users"]})} for r in files[:30]]
s = {"vm": [r for r in rows if r["type"] == "vm"], "summary": [r for r in rows if r["type"] == "summary"], "top_files": top}
p = os.path.join(out, "plan_summary.json")
if os.path.exists(p): s["plan"] = json.load(open(p))
json.dump(s, open(os.path.join(out, "E0_SHARE.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(s.get("plan", s["summary"]), ensure_ascii=False, indent=1))
PY
( cd "$OUT" && shasum -a 256 census.jsonl sample_60s.csv E0_SHARE.json > SHA256SUMS )
echo "E0 done: send back $OUT/E0_SHARE.json, $OUT/sample_60s.csv, $OUT/strata_*.jsonl, $OUT/SHA256SUMS (census.jsonl has full paths: keep it local)"
