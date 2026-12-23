#!/bin/bash
# fbr_sample.sh — read-only 1 Hz memory + Strata health sampler (macOS). Writes CSV to stdout.
# Usage: fbr_sample.sh SECONDS [STRATA_URL]      e.g. fbr_sample.sh 600 http://127.0.0.1:8080
# Columns are bytes except counters. strict_free = vm_stat "Pages free" (already excludes speculative).
set -u
N=${1:?seconds}; URL=${2:-http://127.0.0.1:8080}
echo "utc,strict_free,speculative,file_backed,anonymous,wired,compressor,purgeable,swapouts,swapins,compressions,pageins,swap_used_bytes,pressure,strata_health_code,strata_health_ms"
for ((i=0;i<N;i++)); do
  t0=$(date +%s)
  /usr/bin/vm_stat | /usr/bin/awk -v utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)" '
    /page size of/ { gsub(/[^0-9]/,"",$8); ps=$8 }
    function v(s){ gsub(/\./,"",s); return s+0 }
    /^Pages free:/ {fr=v($3)} /^Pages speculative:/ {sp=v($3)} /^File-backed pages:/ {fb=v($3)}
    /^Anonymous pages:/ {an=v($3)} /^Pages wired down:/ {wi=v($4)} /^Pages occupied by compressor:/ {co=v($5)}
    /^Pages purgeable:/ {pu=v($3)} /^Swapouts:/ {so=v($2)} /^Swapins:/ {si=v($2)} /^Compressions:/ {cm=v($2)} /^Pageins:/ {pi=v($2)}
    END { printf "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,", utc, fr*ps, sp*ps, fb*ps, an*ps, wi*ps, co*ps, pu*ps, so, si, cm, pi }'
  sw=$(/usr/sbin/sysctl -n vm.swapusage | /usr/bin/awk '{for(i=1;i<=NF;i++) if($i=="used"){x=$(i+2); u=substr(x,length(x)); n=substr(x,1,length(x)-1); m=(u=="G")?1073741824:(u=="M")?1048576:1024; printf "%d", n*m}}')
  pr=$(/usr/sbin/sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo -1)
  hc=$(/usr/bin/curl -s -o /dev/null -m 2 -w '%{http_code},%{time_total}' "$URL/health" || echo "000,0")
  code=${hc%%,*}; ms=$(/usr/bin/awk -v s="${hc##*,}" 'BEGIN{printf "%.1f", s*1000}')
  echo "${sw:-0},${pr},${code},${ms}"
  while [ "$(date +%s)" -eq "$t0" ]; do sleep 0.1; done
done
