#!/bin/bash
# usage: ab_phase.sh <config.json> <label> — start serve, run bench, sample RSS/swap, stop serve
set -uo pipefail
cfg="$1"; label="$2"
out="$HOME/AI/Strata-metal-multislot-df2/evidence/df2_r43"
rm -f "$out/.done-$label"
(
  until [ -f "$out/.done-$label" ]; do
    pid=$(pgrep -f "Strata-metal-multislot-df2/build-metal-native/strata" | head -1)
    if [ -n "$pid" ]; then ps -o rss= -p "$pid" | tr -d ' ' | awk -v ts="$(date +%H:%M:%S)" '{print ts" "$1}' >> "$out/rss-$label.txt"; fi
    sysctl -n vm.swapusage >> "$out/swap-$label.txt"
    sleep 5
  done
) &
mon=$!
cd "$HOME/AI/Strata"
# drafting.py:1188 gates Metal DFlash2-on-slots via the SERVER process os.environ, not the config's engine env map
[ "$label" = df2 ] && export STRATA_METAL_DUAL_DF2=1
"$HOME/AI/Strata/.venv/bin/python" "$HOME/AI/Strata-metal-multislot-df2/terminal/serve/server.py" --engine strata --config "$cfg" --host 127.0.0.1 --port 18080 > "$out/server-$label.out" 2>&1 &
srv=$!
rc=0
timeout 720 python3 "$out/ab_bench.py" "$label" "$out" > "$out/bench-$label.log" 2>&1 || rc=$?
touch "$out/.done-$label"; wait "$mon" 2>/dev/null
kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null
pkill -f "Strata-metal-multislot-df2/build-metal-native/strata" 2>/dev/null
sleep 3
pgrep -f "Strata-metal-multislot-df2/build-metal-native/strata" >/dev/null && echo "ENGINE_STILL_UP"
echo "PHASE $label BENCH_RC=$rc"
exit $rc
