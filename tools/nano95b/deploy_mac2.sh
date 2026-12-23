#!/bin/bash
# =============================================================================
# tools/nano95b/deploy_mac2.sh - NemoChonk-Nano-95B-A7B Uncensored on the SECOND 128 GB Mac Studio.
#
# Default = PLAN ONLY: prints what every stage would do and changes nothing.  Each stage runs only when named.
#   ./deploy_mac2.sh plan | preflight | build | download | merge | probe | start | health | stop | rollback
# Hard guards (all stages):
#   * refuses to run on the production Mac (hostname cyliu99deMac-Studio) unless NANO_I_AM_MAC2=1 is set on purpose;
#   * never uses port 8080 and never touches an existing Strata install, launchd job or ~/Library: everything lives
#     under $NANO_HOME (default ~/StrataNano) and the API listens on 127.0.0.1:$NANO_PORT (default 8090);
#   * `download` runs only with NANO_ALLOW_DOWNLOAD=1 (weights must not be fetched before the user says so);
#   * a file whose SHA-256 is not the pinned one is deleted and the stage FAILs.
# Status words printed: PASS / FAIL / NOT_VERIFIED.  Nothing here is verified on a Mac yet (R0 is a plan).
# =============================================================================
set -euo pipefail

NANO_HOME="${NANO_HOME:-$HOME/StrataNano}"
NANO_PORT="${NANO_PORT:-8090}"
NANO_CTX="${NANO_CTX:-262144}"
NANO_QUANT="${NANO_QUANT:-MXFP4_MOE}"            # R0 recommendation; IQ3_XXS is the zero-code fallback ONLY if `probe` says PASS
STRATA_REPO="${STRATA_REPO:-https://github.com/liuxb99/strata}"
STRATA_REF="${STRATA_REF:-research/nano-95b-r0}"  # imported upstream Metal engine (Niko1221/Strata 112694e6) + these tools
XYLO="https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/resolve/main"
STRATA_PACKS="https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/d3b310494081437ae27c6617e733d733ce43a098"
PROD_HOSTNAME="cyliu99deMac-Studio"

# name|url|sha256 (sha "" = not pinned yet: take it from the repo's MANIFEST at download time and record it in the report)
TOKENIZER_FILES=(
  "tokenizer/tekken.json|$STRATA_PACKS/tokenizer/tekken.json|27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
  "tokenizer/tokenizer.json|$STRATA_PACKS/tokenizer/tokenizer.json|d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"
  "tokenizer/chat_template.jinja|$STRATA_PACKS/tokenizer/chat_template.jinja|e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"
  "tokenizer/generation_config.json|$STRATA_PACKS/tokenizer/generation_config.json|cb53cc295b30798eca63e152db641fd89ef51bc06908fb1d99327d1a90998906"
  "tokenizer/tokenizer_config.json|$STRATA_PACKS/tokenizer/tokenizer_config.json|2d171e0b4de9e8064a80bd6a4e3b50e419d32dff0bc2b1a84581bfda941e9347"
)
DMTP5_FILE="NemoChonk-Nano-95B-A7B-DMTP5.strata|$STRATA_PACKS/NemoChonk-Nano-95B-A7B-DMTP5.strata|af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"
case "$NANO_QUANT" in
  IQ3_XXS)   MODEL_PARTS=("NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf|$XYLO/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf|2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c") ;;
  MXFP4_MOE) MODEL_PARTS=("MXFP4_MOE/*-00001-of-00002.gguf|$XYLO/MXFP4_MOE/|" "MXFP4_MOE/*-00002-of-00002.gguf|$XYLO/MXFP4_MOE/|") ;;
  Q3_K_XL)   MODEL_PARTS=("Q3_K_XL/*-00001-of-00002.gguf|$XYLO/Q3_K_XL/|" "Q3_K_XL/*-00002-of-00002.gguf|$XYLO/Q3_K_XL/|") ;;
  *) echo "FAIL unknown NANO_QUANT=$NANO_QUANT"; exit 2 ;;
esac
MERGED="$NANO_HOME/models/NemoChonk-Nano-95B-A7B-Uncensored-$NANO_QUANT.gguf"
SRC="$NANO_HOME/src/strata"
ENGINE="$SRC/engine/build-nemochonk-metal/bin/strata-nemochonk-metal"
RUNCFG="$NANO_HOME/run/nano-$NANO_QUANT.json"
PIDF="$NANO_HOME/run/serve.pid"

say() { printf '%s\n' "$*"; }
guard() {
  local h; h="$(scutil --get LocalHostName 2>/dev/null || hostname -s)"
  if [ "$h" = "$PROD_HOSTNAME" ] && [ "${NANO_I_AM_MAC2:-0}" != "1" ]; then say "FAIL refusing: this is the production Mac ($h). Nano R0 is for the second Mac."; exit 3; fi
  if [ "$NANO_PORT" = "8080" ]; then say "FAIL refusing: port 8080 belongs to the production Strata"; exit 3; fi
}

plan() {
  say "PLAN (nothing changed). NANO_HOME=$NANO_HOME port=$NANO_PORT ctx=$NANO_CTX quant=$NANO_QUANT"
  say " 1 preflight: Apple Silicon, >=120 GiB RAM, macOS >= 26 (Metal 4 kernels; upstream tested 27.x), Xcode Metal toolchain, >= 150 GB free disk, port free"
  say " 2 build    : git clone $STRATA_REPO @ $STRATA_REF -> $SRC ; engine/src/nemochonk/pack/metal/build_mac.sh"
  say " 3 download : (NANO_ALLOW_DOWNLOAD=1 only) tokenizer/* + DMTP5.strata (pinned SHA) + ${#MODEL_PARTS[@]} model part(s); SHA-256 checked"
  say " 4 merge    : split GGUF -> one file with llama-gguf-split --merge (the Metal engine maps ONE file)"
  say " 5 probe    : python3 -I tools/nano95b/gguf_header_probe.py $MERGED  (must say PASS for the Metal loader)"
  say " 6 start    : serve.py --engine strata --config $RUNCFG --host 127.0.0.1 --port $NANO_PORT ; engine args --model <gguf> --ctx $NANO_CTX --spec-pack DMTP5"
  say " 7 health   : /health, one chat, tools/nano95b/acceptance/toolcall_suite.py"
  say " rollback   : stop (SIGTERM, then wait) + move $NANO_HOME aside; nothing outside it was touched"
  say "NOT_VERIFIED: every stage (R0 has no Mac). MXFP4_MOE also needs the R1 engine change (GGUF MXFP4 on Metal) before step 5 can PASS."
}

preflight() {
  guard
  local ok=PASS
  [ "$(uname -m)" = "arm64" ] || { say "FAIL not Apple Silicon"; ok=FAIL; }
  local ram; ram=$(( $(sysctl -n hw.memsize) / 1073741824 ))
  [ "$ram" -ge 120 ] || { say "FAIL RAM ${ram} GiB < 120"; ok=FAIL; }
  local mos; mos="$(sw_vers -productVersion | cut -d. -f1)"
  [ "$mos" -ge 26 ] || { say "FAIL macOS $mos < 26 (Metal 4 kernels)"; ok=FAIL; }
  xcrun -sdk macosx metal --version >/dev/null 2>&1 || { say "FAIL no Metal toolchain (xcodebuild -downloadComponent MetalToolchain)"; ok=FAIL; }
  local free; free=$(df -g "$HOME" | awk 'NR==2{print $4}')
  [ "$free" -ge 150 ] || { say "FAIL ${free} GB free < 150"; ok=FAIL; }
  if lsof -nP -iTCP:"$NANO_PORT" -sTCP:LISTEN >/dev/null 2>&1; then say "FAIL port $NANO_PORT busy"; ok=FAIL; fi
  say "preflight $ok (RAM ${ram} GiB, macOS $mos, free ${free} GB, iogpu.wired_limit_mb=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo ?))"
  [ "$ok" = PASS ]
}

build() {
  guard; mkdir -p "$NANO_HOME/src"
  if [ ! -d "$SRC/.git" ]; then git clone --depth 1 --branch "$STRATA_REF" "$STRATA_REPO" "$SRC"; fi
  git -C "$SRC" rev-parse HEAD
  OUT_DIR="$SRC/engine/build-nemochonk-metal/bin" bash "$SRC/engine/src/nemochonk/pack/metal/build_mac.sh"
  "$ENGINE" --version && say "build PASS (binary runs --version; numerics NOT_VERIFIED)"
}

fetch() {  # name url sha
  local name="$1" url="$2" sha="$3" dst="$NANO_HOME/models/$1"
  mkdir -p "$(dirname "$dst")"
  if [ -f "$dst" ] && [ -n "$sha" ] && [ "$(shasum -a 256 "$dst" | cut -d' ' -f1)" = "$sha" ]; then say "PASS have $name"; return; fi
  curl -fL --retry 5 -C - -o "$dst.part" "$url"
  mv "$dst.part" "$dst"
  local got; got="$(shasum -a 256 "$dst" | cut -d' ' -f1)"
  if [ -n "$sha" ] && [ "$got" != "$sha" ]; then rm -f "$dst"; say "FAIL sha256 $name"; exit 4; fi
  say "${sha:+PASS}${sha:-NOT_VERIFIED} $name sha256=$got"
}

download() {
  guard
  [ "${NANO_ALLOW_DOWNLOAD:-0}" = "1" ] || { say "FAIL downloads are off (set NANO_ALLOW_DOWNLOAD=1 once the user allows it)"; exit 5; }
  for row in "${TOKENIZER_FILES[@]}" "$DMTP5_FILE"; do IFS='|' read -r n u s <<<"$row"; fetch "$n" "$u" "$s"; done
  say "model parts for $NANO_QUANT: read exact part names + sizes + SHA-256 from $XYLO/../raw/main/MANIFEST, then fetch each with the same SHA check"
  if [ "$NANO_QUANT" = IQ3_XXS ]; then IFS='|' read -r n u s <<<"${MODEL_PARTS[0]}"; fetch "$n" "$u" "$s"; fi
}

merge() {
  guard
  [ "$NANO_QUANT" = IQ3_XXS ] && { say "PASS single file, no merge"; return; }
  command -v llama-gguf-split >/dev/null || { say "FAIL llama-gguf-split not found (build llama.cpp tools; it is architecture-agnostic)"; exit 6; }
  local first; first="$(ls "$NANO_HOME/models/$NANO_QUANT/"*-00001-of-*.gguf)"
  llama-gguf-split --merge "$first" "$MERGED"
  say "merge done -> $MERGED (NOT_VERIFIED until probe PASS)"
}

model_file() { if [ "$NANO_QUANT" = IQ3_XXS ]; then echo "$NANO_HOME/models/${MODEL_PARTS[0]%%|*}"; else echo "$MERGED"; fi; }
probe() { guard; mkdir -p "$NANO_HOME/run"; python3 -I "$SRC/tools/nano95b/gguf_header_probe.py" "$(model_file)" --out "$NANO_HOME/run/probe-$NANO_QUANT.json"; }

start() {
  guard; mkdir -p "$NANO_HOME/run"
  local model; model="$(model_file)"
  python3 - "$RUNCFG" "$ENGINE" "$model" "$NANO_CTX" "$NANO_HOME" "$NANO_PORT" <<'PY'
import json, sys
p, exe, model, ctx, home, port = sys.argv[1:]
cfg = {"exe": exe, "args": ["--model", model, "--ctx", ctx, "--spec-pack", f"{home}/models/NemoChonk-Nano-95B-A7B-DMTP5.strata"],
       "cwd": f"{home}/src/strata/terminal", "tokenizer": f"{home}/models/tokenizer", "model_name": "nemochonk-nano-95b-uncensored",
       "arch": "nemochonk", "family": "nemochonk", "backend": "metal", "port": int(port), "drafting": "off", "log": f"{home}/run/engine.log", "lib_dirs": []}
json.dump(cfg, open(p, "w"), indent=2)
PY
  nohup python3 "$SRC/terminal/serve/server.py" --engine strata --config "$RUNCFG" --host 127.0.0.1 --port "$NANO_PORT" \
        --ready-file "$NANO_HOME/run/ready.json" >"$NANO_HOME/run/serve.log" 2>&1 &
  echo $! >"$PIDF"; say "started pid $(cat "$PIDF") on 127.0.0.1:$NANO_PORT (NOT_VERIFIED until health)"
}

health() {
  curl -fsS "http://127.0.0.1:$NANO_PORT/health" && echo
  python3 "$SRC/tools/nano95b/acceptance/toolcall_suite.py" --base-url "http://127.0.0.1:$NANO_PORT/v1" --model nemochonk-nano-95b-uncensored \
          --label "nano-$NANO_QUANT" --out "$NANO_HOME/run/toolcall-$NANO_QUANT.jsonl"
}

stop() {
  [ -f "$PIDF" ] || { say "nothing to stop"; return; }
  local pid; pid="$(cat "$PIDF")"
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -0 "$pid" 2>/dev/null && say "FAIL pid $pid still running after 60 s (left alone: no SIGKILL)" || { rm -f "$PIDF"; say "PASS stopped"; }
}

rollback() { guard; stop; [ -d "$NANO_HOME" ] && mv "$NANO_HOME" "$NANO_HOME.rolledback.$(date +%Y%m%d%H%M%S)"; say "PASS rolled back: $NANO_HOME moved aside; nothing outside it was changed"; }

case "${1:-plan}" in
  plan) plan ;; preflight) preflight ;; build) build ;; download) download ;; merge) merge ;; probe) probe ;;
  start) start ;; health) health ;; stop) stop ;; rollback) rollback ;;
  *) say "usage: $0 plan|preflight|build|download|merge|probe|start|health|stop|rollback"; exit 2 ;;
esac
