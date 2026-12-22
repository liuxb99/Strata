#!/bin/bash
# R3 G3.2 — 閒置程序盤點與分類（唯讀，絕不送出任何訊號）
# Read-only inventory + classification. Sends NO signal, runs no kill/launchctl bootout/purge.
# Classes: PROTECTED / CANDIDATE_AI_IDLE / AI_BUSY / OTHER. CANDIDATE is only a proposal for the user.
#
# Usage: bash proc_inventory.sh <proc_ledger.tsv from proc_ledger.swift> [outdir]
set -u
TSV="${1:?need proc_ledger.tsv}"
OUT="${2:-$(dirname "$TSV")}"
mkdir -p "$OUT"

# Protected (never candidates). Extend only with the user's word.
PROTECTED_RE='(strata|director|rdc|directwork|parsec|tailscale|hermes|chatgpt|WindowServer|kernel_task|launchd|loginwindow|coreaudiod|mds|backupd|sshd|Finder|Dock|SystemUIServer|cfprefsd|opendirectoryd|securityd|trustd|bluetoothd|airportd|configd|powerd|syslogd|logd|notifyd|distnoted|usernoted)'
# AI inference / test process name or path hints.
AI_RE='(mmh3|h3|tela|llama|llama-server|ollama|lmstudio|LM Studio|mlx|python|python3|uv|comfy|DrawThings|draw-things|gRPCServerCLI|koboldcpp|whisper|sd-|stable|diffus|torch|exo|vllm|mistral|qwen|swift-transformers|test|bench)'

echo "## listeners"; lsof -nP -iTCP -sTCP:LISTEN 2>/dev/null > "$OUT/listen.txt"; cat "$OUT/listen.txt"
echo "## established"; lsof -nP -iTCP -sTCP:ESTABLISHED 2>/dev/null > "$OUT/established.txt"; wc -l < "$OUT/established.txt"
echo "## launchd user agents"; launchctl list > "$OUT/launchctl.txt" 2>/dev/null; wc -l < "$OUT/launchctl.txt"

# Protected set, closed over children (PPID) so helpers of protected services are protected too.
tail -n +2 "$TSV" | awk -F'\t' -v re="$PROTECTED_RE" '
  { pid[NR]=$1; pp[NR]=$2; hay=tolower($3" "$9); if (hay ~ tolower(re)) prot[$1]=1 }
  END { do { changed=0; for (i in pid) if (!(pid[i] in prot) && (pp[i] in prot)) { prot[pid[i]]=1; changed=1 } } while (changed)
        for (p in prot) print p }' > "$OUT/protected_pids.txt"

printf 'class\tpid\tppid\tname\tfootprint_GiB\tpeak_GiB\tcpu_pct\tage_s\tlisten\testab\twritable_user_files\tpath\n' > "$OUT/classified.tsv"
tail -n +2 "$TSV" | while IFS=$'\t' read -r pid ppid name foot peak rss cpu age path; do
  hay="$name $path"
  listen=$(awk -v p="$pid" '$2==p{print $9}' "$OUT/listen.txt" | paste -sd, -)
  estab=$(awk -v p="$pid" '$2==p' "$OUT/established.txt" | wc -l | tr -d ' ')
  if grep -qx "$pid" "$OUT/protected_pids.txt"; then cls=PROTECTED
  elif echo "$hay" | grep -Eiq "$AI_RE"; then
    # idle = window CPU < 1% and no established TCP. GPU in-flight is checked separately (ioreg/footprint/powermetrics).
    if awk -v c="$cpu" 'BEGIN{exit !(c<1.0)}' && [ "$estab" = "0" ]; then cls=CANDIDATE_AI_IDLE; else cls=AI_BUSY; fi
  else cls=OTHER; fi
  w=""
  if [ "$cls" = CANDIDATE_AI_IDLE ]; then
    # Unsaved-data hint: regular files this process holds open for write under $HOME (lsof FD mode w/u).
    w=$(lsof -nP -p "$pid" 2>/dev/null | awk -v h="$HOME" '$4 ~ /[0-9]+[wu]/ && $5=="REG" && index($9,h)==1 {print $9}' | head -5 | paste -sd'|' -)
    footprint "$pid" > "$OUT/footprint.$pid.txt" 2>&1 || true   # per-category, incl. IOAccelerator (graphics)
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cls" "$pid" "$ppid" "$name" "$foot" "$peak" "$cpu" "$age" "$listen" "$estab" "$w" "$path" >> "$OUT/classified.tsv"
done
echo "## candidates (proposal only — exit requires the user's per-process OK)"
awk -F'\t' 'NR==1 || $1=="CANDIDATE_AI_IDLE"' "$OUT/classified.tsv" | column -t -s $'\t'
echo "## protected seen"
awk -F'\t' '$1=="PROTECTED"{print $2"\t"$4"\t"$5}' "$OUT/classified.tsv" | sort -t$'\t' -k3 -nr | head -30
