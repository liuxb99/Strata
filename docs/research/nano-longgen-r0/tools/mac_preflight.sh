#!/bin/sh
# E0-Mac (for 小豆): what does the live 8080 Nano really run?  READ-ONLY.
#   sh mac_preflight.sh OUT_DIR [--hash-weights]
# GET-only calls to 8080 (/v1/status /metrics /props /slots), `ps` of the running engine, SHA256 of the engine
# binary / metallib / pinned MXFP4 MSL found in its arguments, memory state.  --hash-weights also hashes the two
# GGUF shards (about 53 GB of reads; the pages are shared with 8080's own read-only mapping, nothing is written).
# Changes nothing: no restart, no signal, no POST.  8080 needs an API key on the LAN: set STRATA_KEY to send it.
set -u
OUT=${1:?usage: mac_preflight.sh OUT_DIR [--hash-weights]}
HASHW=${2:-}
PORT=${PORT:-8080}
mkdir -p "$OUT"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$OUT/preflight.log"; }
AUTH=""; [ -n "${STRATA_KEY:-}" ] && AUTH="Authorization: Bearer $STRATA_KEY"
for p in /v1/status /metrics /props /slots; do
  f="$OUT/http$(echo "$p" | tr '/' '_').json"
  if [ -n "$AUTH" ]; then curl -s -m 10 -H "$AUTH" "http://127.0.0.1:$PORT$p" >"$f"; else curl -s -m 10 "http://127.0.0.1:$PORT$p" >"$f"; fi
  log "GET $p -> $(wc -c <"$f") bytes"
done
ps -axo pid,lstart,rss,command | grep -E 'strata-nemochonk|serve/server.py|strata_serve' | grep -v grep >"$OUT/ps.txt"
log "engine processes: $(wc -l <"$OUT/ps.txt")"
# executables, metallib, MSL and model shards named in the engine's own arguments
grep -oE '(/[^ ]+(strata-nemochonk[^ ]*|\.metallib|\.metal|\.gguf|\.strata))' "$OUT/ps.txt" | sort -u >"$OUT/artifacts.txt"
: >"$OUT/sha256.txt"
while read -r f; do
  [ -f "$f" ] || continue
  case "$f" in *.gguf) [ "$HASHW" = "--hash-weights" ] || { echo "skipped(size $(stat -f%z "$f"))  $f" >>"$OUT/sha256.txt"; continue; };; esac
  shasum -a 256 "$f" >>"$OUT/sha256.txt"
done <"$OUT/artifacts.txt"
# the MXFP4 MSL is passed by environment, not argv: record the documented pin to compare against
echo "expected NC_MXFP4_METAL_SOURCE sha256 9acd86651c5196df91a1c772b492e2fdf5a43e815cb72704dfc063043c490196 (nc_engine.mm mx_pin)" >>"$OUT/sha256.txt"
# the launch plist(s) hold the env (NC_TMAX, NC_MAP_RO, NC_REPACK, NC_MXFP4_METAL_SOURCE ...); copy names+values except secrets
for pl in "$HOME"/Library/LaunchAgents/*strata* "$HOME"/Library/LaunchAgents/*nano* ; do
  [ -f "$pl" ] || continue
  plutil -convert json -o - "$pl" 2>/dev/null | python3 -c 'import json,sys,re
d=json.load(sys.stdin)
env=d.get("EnvironmentVariables",{})
print(json.dumps({"label":d.get("Label"),"args":d.get("ProgramArguments"),"env":{k:("<redacted>" if re.search("KEY|TOKEN|SECRET|PASS",k) else v) for k,v in env.items()}},ensure_ascii=False))' >>"$OUT/launch_config.jsonl"
done
{ sw_vers; sysctl -n hw.memsize machdep.cpu.brand_string; sysctl vm.swapusage kern.memorystatus_vm_pressure_level; vm_stat; memory_pressure -Q 2>/dev/null; } >"$OUT/memory.txt" 2>&1
log "done; read $OUT/*.json, ps.txt, sha256.txt, launch_config.jsonl, memory.txt"
