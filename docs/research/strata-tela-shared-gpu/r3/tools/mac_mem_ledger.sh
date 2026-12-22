#!/bin/bash
# R3 G3.1 — Mac Studio 記憶體帳本（唯讀）
# Read-only memory ledger for the Mac Studio. No sudo, no purge, no kill, no sysctl write.
# 不使用 `memory_pressure`（無參數時會主動製造壓力），不呼叫 8080 推理，只讀 /health。
#
# Usage: bash mac_mem_ledger.sh [samples=3] [interval_s=5] [outdir]
set -u
SAMPLES="${1:-3}"
INTERVAL="${2:-5}"
OUT="${3:-$HOME/r3-ledger-$(date +%Y%m%dT%H%M%S)}"
mkdir -p "$OUT"
exec > >(tee "$OUT/ledger.txt") 2>&1

echo "# R3 memory ledger  host=$(hostname -s)  start=$(date -u +%FT%TZ)"
sw_vers
sysctl -n hw.model machdep.cpu.brand_string hw.memsize hw.pagesize vm.pagesize 2>/dev/null
echo

echo "## GPU wired-limit sysctls (READ ONLY; 0 = system default)"
sysctl -a 2>/dev/null | grep -E '^(iogpu\.|debug\.iogpu\.)' || echo "no iogpu sysctl visible"
echo

echo "## VM tunables / thresholds (read only)"
sysctl vm.page_free_target vm.page_free_count vm.page_speculative_count vm.page_purgeable_count \
  vm.swapusage vm.compressor_mode kern.memorystatus_vm_pressure_level kern.memorystatus_level 2>/dev/null
echo

PAGE=$(sysctl -n hw.pagesize)
for i in $(seq 1 "$SAMPLES"); do
  echo "## sample $i  $(date -u +%FT%TZ)"
  vm_stat > "$OUT/vm_stat.$i.txt"
  cat "$OUT/vm_stat.$i.txt"
  # GiB view. vm_stat "Pages free" = free_count - speculative_count (system_cmds vm_stat.c).
  awk -v page="$PAGE" -F: '
    /Pages free/              {f=$2} /Pages active/ {a=$2} /Pages inactive/ {in_=$2}
    /Pages speculative/       {s=$2} /Pages throttled/ {t=$2} /Pages wired down/ {w=$2}
    /Pages purgeable/         {p=$2} /File-backed pages/ {fb=$2} /Anonymous pages/ {an=$2}
    /Pages stored in compressor/ {cs=$2} /Pages occupied by compressor/ {co=$2}
    /^Swapouts/ {so=$2}
    END {
      g=page/1073741824;
      printf "LEDGER_GiB free_strict=%.3f speculative=%.3f active=%.3f inactive=%.3f wired=%.3f compressor_occupied=%.3f compressed_logical=%.3f file_backed=%.3f anonymous=%.3f purgeable=%.3f throttled=%.3f swapouts_pages=%d\n",
        f*g,s*g,a*g,in_*g,w*g,co*g,cs*g,fb*g,an*g,p*g,t*g,so;
      printf "LEDGER_GiB sum(free+spec+active+inactive+wired+compressor+throttled)=%.3f\n", (f+s+a+in_+w+co+t)*g;
      printf "GATE strict_free_pages=%d need=2373718 (36.22 GiB) pass=%s\n", f, (f>=2373718?"yes":"no");
    }' "$OUT/vm_stat.$i.txt"
  sysctl vm.swapusage kern.memorystatus_vm_pressure_level 2>/dev/null
  echo "## GPU (IOAccelerator PerformanceStatistics, no sudo)"
  ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | tr ',' '\n' | \
    grep -E '"(In use system memory|In use system memory \(driver\)|Alloc system memory|Device Utilization %|Renderer Utilization %|Tiler Utilization %|recoveryCount|lastRecoveryTime)"' || echo "ioreg: no PerformanceStatistics"
  echo "## Strata /health (no inference request)"
  curl -s -o /dev/null -m 2 -w 'strata_health_http=%{http_code} t=%{time_total}s\n' http://127.0.0.1:8080/health || echo "strata_health_http=ERR"
  [ "$i" -lt "$SAMPLES" ] && sleep "$INTERVAL"
done
echo "# done  out=$OUT"
