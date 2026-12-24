#!/bin/bash
# Isolated encoder-only test; uses existing 8080 aggregate metrics as safety signal.
set -euo pipefail
root="${1:?absolute matrix/build directory}"; mmproj="${2:?existing mmproj}"; out="${3:?new result directory}"
test -d "$root/matrix" && test -f "$mmproj" && test ! -e "$out"
mkdir "$out"
child=""
stop_child(){ if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi; }
trap stop_child EXIT INT TERM
sample(){
 curl -fsS --max-time 8 'http://127.0.0.1:8080/metrics?memory_ledger=1' |
  jq -ce '{running:.live.running,queued:.live.queued,free:.memoryLedger.strictFreeBytes,pressure:.memoryLedger.pressureLevel,swapout:.memoryLedger.swapOutPages}'
}
# Start only when no current business requests, with bounded 2 GiB bench budget
# and >=24 GiB strict Free for this small isolation test. Never stop Strata.
until_ts=$(( $(date +%s) + 240 ))
for shape in 84x84 448x448 560x560 560x700 700x560 672x672 1024x1024; do
 for kind in baseline candidate; do
  tag="$shape-$kind"
  while :; do
   j=$(sample) || j='{}'
   printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$tag" "$j" >> "$out/admission.log"
   if printf '%s' "$j" | jq -e '.running==0 and .queued==0 and .pressure==1 and .free>=25769803776' >/dev/null;then break;fi
   if [ "$(date +%s)" -ge "$until_ts" ];then echo "BLOCKED_IDLE $tag";exit 20;fi
   sleep 15
  done
  before=$(printf '%s' "$j" | jq -r .swapout)
  "$root/bench-$kind" "$mmproj" "$root/matrix/$shape.png" "$out/$tag.bf16" > "$out/$tag.log" 2>&1 &
  child=$!
  while kill -0 "$child" 2>/dev/null;do
   sleep 2
   kill -0 "$child" 2>/dev/null || break
   j=$(sample) || j='{}'
   printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$tag" "$j" >> "$out/admission.log"
   if ! printf '%s' "$j" | jq -e --argjson swap "$before" '.running==0 and .queued==0 and .pressure==1 and .swapout==$swap and .free>=21474836480' >/dev/null;then
     echo "BLOCKED_BUSY_OR_PRESSURE $tag";stop_child;child="";exit 21
   fi
  done
  if wait "$child";then child="";else rc=$?;child="";echo "BENCH_FAIL $tag rc=$rc";exit "$rc";fi
  grep '^BENCH_PASS' "$out/$tag.log"
 done
 if cmp -s "$out/$shape-baseline.bf16" "$out/$shape-candidate.bf16";then echo "BIT_EXACT $shape";else echo "NUMERICAL_DIFF $shape";exit 22;fi
done
