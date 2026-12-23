#!/bin/bash
# fbr_trial.sh — staged eviction trials E1/E2/E3. CHANGES MEMORY STATE (drops clean, unused file cache only).
# Never run without the user's explicit yes for that stage. No sudo, no signals, no purge, no Strata files.
#   E1 control: own 2 GiB temp file only — proves mincore + msync(MS_INVALIDATE) semantics on this macOS build.
#   E2 partial: evict up to FBR_E2_GIB (default 8) from the real plan, then watch regrowth 600 s.
#   E3 gap:     evict up to the plan budget (gap to 36.22 GiB + margin), then check the threshold holds 120 s.
# Usage: FBR_USER_APPROVED=E1 FBR_LEASE=<id> fbr_trial.sh E1 OUTDIR
#        FBR_USER_APPROVED=E2 FBR_LEASE=<id> fbr_trial.sh E2 OUTDIR PLAN.tsv
#        FBR_USER_APPROVED=E3 FBR_LEASE=<id> fbr_trial.sh E3 OUTDIR PLAN.tsv PLAN_SUMMARY.json
set -eu
ST=${1:?stage}; OUT=${2:?outdir}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); cd "$(dirname "$0")"
[ "${FBR_USER_APPROVED:-}" = "$ST" ] || { echo "refused: set FBR_USER_APPROVED=$ST only after the user approved stage $ST"; exit 2; }
[ -n "${FBR_LEASE:-}" ] || { echo "refused: FBR_LEASE (Director lease id) required"; exit 2; }
[ "$(id -u)" = 0 ] && { echo "do not run as root"; exit 2; }
clang -O2 -Wall -o "$OUT/fbr_census" fbr_census.c; clang -O2 -Wall -o "$OUT/fbr_evict" fbr_evict.c
THR=38890995712   # 2373718 x 16384

precheck() {
  local p h s1 s2
  p=$(/usr/sbin/sysctl -n kern.memorystatus_vm_pressure_level); [ "$p" = 1 ] || { echo "ABORT precheck pressure=$p"; exit 3; }
  h=$(/usr/bin/curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8080/health); [ "$h" = 200 ] || { echo "ABORT strata health=$h"; exit 3; }
  s1=$(/usr/bin/vm_stat | awk '/^Swapouts:/{gsub(/\./,"",$2);print $2}'); sleep 10
  s2=$(/usr/bin/vm_stat | awk '/^Swapouts:/{gsub(/\./,"",$2);print $2}'); [ "$s1" = "$s2" ] || { echo "ABORT swapouts moving ($s1 -> $s2)"; exit 3; }
}

./strata_probe.sh > "$OUT/strata_before.jsonl"
precheck
case "$ST" in
E1)
  D="$HOME/fbr-control"; mkdir -p "$D"; F="$D/control-2g.bin"
  dd if=/dev/zero of="$F" bs=16m count=128 2>/dev/null; sync; cat "$F" > /dev/null
  "$OUT/fbr_census" --scan "$D" --min-mib 1 --budget-s 30 > "$OUT/census_control.jsonl"
  echo '{"protected_process_names":[],"protected_path_prefixes":[],"h3_warm_path_prefixes":[]}' > "$OUT/protect_none.json"
  python3 fbr_plan.py "$OUT/census_control.jsonl" --protect "$OUT/protect_none.json" --plan-out "$OUT/plan_control.tsv" > /dev/null
  "$OUT/fbr_evict" --plan "$OUT/plan_control.tsv" --budget-gib 2 --receipt "$OUT/receipt_E1.jsonl" --execute --lease "$FBR_LEASE"
  "$OUT/fbr_census" --scan "$D" --min-mib 1 --budget-s 30 > "$OUT/census_control_after.jsonl"
  rm -f "$F"; rmdir "$D" 2>/dev/null || true
  ;;
E2)
  PLAN=${3:?plan}; ./fbr_sample.sh 660 > "$OUT/sample.csv" & SP=$!; sleep 30
  "$OUT/fbr_evict" --plan "$PLAN" --budget-gib "${FBR_E2_GIB:-8}" --max-seconds 120 --receipt "$OUT/receipt_E2.jsonl" --execute --lease "$FBR_LEASE" || true
  wait $SP
  ;;
E3)
  PLAN=${3:?plan}; SUM=${4:?summary}
  B=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['budget_gib'])" "$SUM")
  ./fbr_sample.sh 240 > "$OUT/sample.csv" & SP=$!; sleep 30
  "$OUT/fbr_evict" --plan "$PLAN" --budget-gib "$B" --max-seconds 180 --receipt "$OUT/receipt_E3.jsonl" --execute --lease "$FBR_LEASE" || true
  wait $SP
  python3 - "$OUT/sample.csv" "$THR" > "$OUT/E3_threshold.json" <<'PY'
import csv, json, sys
rows = list(csv.DictReader(open(sys.argv[1]))); thr = int(sys.argv[2])
fr = [int(r["strict_free"]) for r in rows]; best = max(range(len(fr)), key=lambda i: fr[i]) if fr else None
hold = 0
if best is not None:
    for v in fr[best:]:
        if v >= thr: hold += 1
        else: break
so = [int(r["swapouts"]) for r in rows]
print(json.dumps({"threshold_bytes": thr, "max_strict_free_gib": round(max(fr) / 2**30, 3) if fr else None,
                  "passed_threshold": bool(fr) and max(fr) >= thr, "seconds_held_from_peak": hold,
                  "swapouts_delta": (so[-1] - so[0]) if so else None,
                  "pressure_max": max(int(r["pressure"]) for r in rows) if rows else None,
                  "strata_health_non200": sum(1 for r in rows if r["strata_health_code"] != "200")}, indent=1))
PY
  cat "$OUT/E3_threshold.json"
  ;;
*) echo "unknown stage"; exit 2;;
esac
./strata_probe.sh > "$OUT/strata_after.jsonl"
echo "stage $ST done; receipts in $OUT"
