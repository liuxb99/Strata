#!/bin/bash
# strata_probe.sh — Strata 8080 health/latency probe.
#   default: read-only GET /health and GET /metrics (no inference).
#   --chat : ALSO sends 4 concurrent short chat requests (max_tokens 16) — this USES Strata; run only with the user's yes.
set -u
URL=${STRATA_URL:-http://127.0.0.1:8080}; CHAT=0; [ "${1:-}" = "--chat" ] && CHAT=1
utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
r=$(/usr/bin/curl -s -o /dev/null -m 3 -w '%{http_code} %{time_total}' "$URL/health"); echo "{\"utc\":\"$(utc)\",\"probe\":\"health\",\"result\":\"$r\"}"
m=$(/usr/bin/curl -s -m 3 "$URL/metrics" | /usr/bin/shasum -a 256 | cut -c1-16); echo "{\"utc\":\"$(utc)\",\"probe\":\"metrics_sha16\",\"result\":\"$m\"}"
if [ $CHAT = 1 ]; then
  for s in 1 2 3 4; do
    ( body="{\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: SLOT$s\"}],\"max_tokens\":16,\"temperature\":0}"
      out=$(/usr/bin/curl -s -m 120 -w '\n%{http_code} %{time_starttransfer} %{time_total}' -H 'Content-Type: application/json' -d "$body" "$URL/v1/chat/completions")
      tail=$(printf '%s' "$out" | tail -1); ok=$(printf '%s' "$out" | grep -c "SLOT$s")
      echo "{\"utc\":\"$(utc)\",\"probe\":\"chat_slot$s\",\"result\":\"$tail\",\"content_match\":$ok}" ) &
  done; wait
fi
