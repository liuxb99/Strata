#!/bin/sh
# Isolated research runs of the Nano Metal engine for R0 (for 小豆).  NEVER touches 8080: it starts its own
# short-lived engine process (no --serve, no port), guarded by mac_guard.sh (8080 wins every conflict).
#
#   sh mac_sweep.sh golden OUT IDS_DIR      E1/E3/E4: teacher-forced logits, ctx x KV sweep, one record per position
#   sh mac_sweep.sh trace  OUT IDS_JSON     E2: per-block residual traces of the first TRACE_N tokens, pairwise diff
#   sh mac_sweep.sh dmtp   OUT IDS_JSON     E6: greedy N tokens with and without the DMTP5 drafter, token-by-token
#   sh mac_sweep.sh quality OUT IN_DIR      E1Q: Basalt quality suite inputs, NC_GOLDEN_TEACHER_K=256, per KV in QKVS
#
# Required env: BIN (research build of this branch), METALLIB, MODEL (first GGUF shard, the live one),
#               MXSRC (the pinned MXFP4 MSL, sha256 9acd8665...)
# Optional env: CTXS (default "16384 32768 65536 131072 262144"), KVS (default "q4_0 fq8_0 fp16"),
#               REF_CTX (262144), REF_KV (fp16), TRACE_N (2112), DMTP_GEN (1024), SPEC_PACK, MIN_AVAIL_GIB (24),
#               PYTHON (python3)
# IDS_DIR holds <id>.ids.json files ({"ids":[...]}); every sequence must be shorter than the smallest ctx used
# with it (sequences longer than a ctx are skipped for that ctx, never truncated silently).
set -u
MODE=${1:?mode}; OUT=${2:?out}; SRC=${3:?input}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/mac_guard.sh"
: "${BIN:?}" "${METALLIB:?}" "${MODEL:?}" "${MXSRC:?}"
PY=${PYTHON:-python3}
CTXS=${CTXS:-"16384 32768 65536 131072 262144"}
KVS=${KVS:-"q4_0 fq8_0 fp16"}
REF_CTX=${REF_CTX:-262144}; REF_KV=${REF_KV:-fp16}
mkdir -p "$OUT"; LOG="$OUT/sweep.log"
echo "$(date -u +%FT%TZ) mode=$MODE bin=$(shasum -a 256 "$BIN" | cut -c1-16) metallib=$(shasum -a 256 "$METALLIB" | cut -c1-16) mxsrc=$(shasum -a 256 "$MXSRC" | cut -c1-16)" >>"$LOG"

engine() {  # engine <ctx> <kv> <stderr-file> args... ; returns 0 ok, 3 guard stop, 4 invalid config, other = engine error
  c=$1; k=$2; e=$3; shift 3
  if ! gate_start "$LOG"; then echo "SKIPPED_MEMORY ctx=$c kv=$k" >>"$LOG"; return 3; fi
  NC_MAP_RO=1 NC_REPACK=0 NC_MXFP4_METAL_SOURCE="$MXSRC" NC_TMAX=${NC_TMAX:-256} \
    "$BIN" --model "$MODEL" --metallib "$METALLIB" --ctx "$c" --kv "$k" "$@" 2>"$e" &
  pid=$!
  watch_pid "$pid" "$LOG"; rc=$?
  if grep -q "stepping down context" "$e"; then echo "INVALID ctx=$c kv=$k: engine stepped the context down" >>"$LOG"; return 4; fi
  if ! grep -q "DSA KV format=$k .*context=$c" "$e"; then echo "INVALID ctx=$c kv=$k: format/context line missing" >>"$LOG"; return 4; fi
  return $rc
}

case "$MODE" in
golden)
  for j in "$SRC"/*.ids.json; do
    id=$(basename "$j" .ids.json); n=$($PY -c "import json,sys;d=json.load(open(sys.argv[1]));print(len(d['ids'] if isinstance(d,dict) else d))" "$j")
    W="$OUT/$id"; mkdir -p "$W/in_ref" "$W/in_t"
    $PY "$HERE/make_golden_input.py" --ids "$j" --out "$W/in_ref/$id.tids.bin" >>"$LOG"
    # reference twice: the repeat measures run-to-run determinism, the floor for every other comparison
    for rep in ref ref2; do
      engine "$REF_CTX" "$REF_KV" "$W/$rep.stderr" --golden-in "$W/in_ref" --golden-out "$W/out_$rep" || { echo "reference failed for $id" >>"$LOG"; continue 2; }
    done
    $PY "$HERE/make_golden_input.py" --ids "$j" --out "$W/in_t/$id.tids.bin" --teacher-from "$W/out_ref/$id.bin" >>"$LOG"
    engine "$REF_CTX" "$REF_KV" "$W/ref_t.stderr" --golden-in "$W/in_t" --golden-out "$W/out_ref_t"
    $PY "$HERE/golden_compare.py" "$W/out_ref/$id.bin" "$W/out_ref2/$id.bin" --json "$W/cmp_ref_vs_ref2.json" >/dev/null
    ORDERED="$REF_CTX $(for c in $CTXS; do [ "$c" = "$REF_CTX" ] || printf '%s ' "$c"; done)"   # REF_CTX first: later ctx compare against it
    for c in $ORDERED; do
      [ "$n" -lt "$c" ] || { echo "skip $id ctx=$c: $n tokens do not fit" >>"$LOG"; continue; }
      for k in $KVS; do
        [ "$c" = "$REF_CTX" ] && [ "$k" = "$REF_KV" ] && continue
        tag="c${c}_${k}"
        engine "$c" "$k" "$W/$tag.stderr" --golden-in "$W/in_t" --golden-out "$W/out_$tag" || continue
        $PY "$HERE/golden_compare.py" "$W/out_ref_t/$id.bin" "$W/out_$tag/$id.bin" --cand-teacher-is-ref \
            --json "$W/cmp_$tag.json" --csv "$W/cmp_$tag.csv" >/dev/null
        # the ctx question proper: same KV, ctx vs REF_CTX (expected bitwise identical, see 01_SOURCE_AUDIT S1)
        if [ "$k" != "$REF_KV" ] && [ -f "$W/out_c${REF_CTX}_${k}/$id.bin" ] && [ "$c" != "$REF_CTX" ]; then
          $PY "$HERE/golden_compare.py" "$W/out_c${REF_CTX}_${k}/$id.bin" "$W/out_$tag/$id.bin" --json "$W/cmpctx_$tag.json" >/dev/null
        fi
      done
    done
  done ;;
trace)
  N=${TRACE_N:-2112}
  $PY - "$SRC" "$N" "$OUT/prompt.txt" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); ids=(d["ids"] if isinstance(d,dict) else d)[:int(sys.argv[2])]
assert len(ids)%8==0, "TRACE_N must be a multiple of 8 (all-logits slices by 8)"
open(sys.argv[3],"w").write("t "+" ".join(map(str,ids))+"\n")
EOF
  for cfg in "$REF_CTX:$REF_KV" "16384:$REF_KV" "$REF_CTX:q4_0" "$REF_CTX:fq8_0"; do
    c=${cfg%%:*}; k=${cfg##*:}; tag="c${c}_${k}"
    engine "$c" "$k" "$OUT/$tag.stderr" --prompts "$OUT/prompt.txt" --all-logits --gen 1 --out "$OUT/$tag.logits.jsonl" --trace "$OUT/$tag.trace"
  done
  for tag in "c16384_$REF_KV" "c${REF_CTX}_q4_0" "c${REF_CTX}_fq8_0"; do
    [ -f "$OUT/$tag.trace" ] && $PY "$HERE/trace_diff.py" "$OUT/c${REF_CTX}_${REF_KV}.trace" "$OUT/$tag.trace" \
        --tokens-per-call 8 --blocks-per-call 40 --json "$OUT/tracediff_$tag.json" >/dev/null
  done
  echo "traces are large ($(du -sh "$OUT" | cut -f1)); keep the tracediff_*.json, delete *.trace after review" >>"$LOG" ;;
quality)
  # E1Q: SRC = IN_DIR from `strata_quality_bridge.py make-inputs` (conv_N.tids.bin, 256 teacher ids each).
  # One engine process per KV format scores every conversation; then convert for Basalt's score.py.
  export NC_GOLDEN_TEACHER_K=256
  for k in ${QKVS:-"q4_0 fp16"}; do
    engine "$REF_CTX" "$k" "$OUT/quality_$k.stderr" --golden-in "$SRC" --golden-out "$OUT/golden_$k" || continue
    echo "next: $PY $HERE/strata_quality_bridge.py to-basalt REF.safetensors $OUT/golden_$k $OUT/txt_$k" >>"$LOG"
  done
  unset NC_GOLDEN_TEACHER_K ;;
dmtp)
  G=${DMTP_GEN:-1024}; : "${SPEC_PACK:?set SPEC_PACK to the live DMTP5 .strata}"
  $PY -c "import json,sys;d=json.load(open(sys.argv[1]));print('d '+' '.join(map(str,d['ids'] if isinstance(d,dict) else d)))" "$SRC" >"$OUT/prompt.txt"
  engine "$REF_CTX" q4_0 "$OUT/plain.stderr" --prompts "$OUT/prompt.txt" --gen "$G" --no-spec >"$OUT/plain.stdout"
  engine "$REF_CTX" q4_0 "$OUT/spec.stderr" --prompts "$OUT/prompt.txt" --gen "$G" --spec-pack "$SPEC_PACK" --draft-k 1 >"$OUT/spec.stdout"
  $PY - "$OUT/plain.stdout" "$OUT/spec.stdout" "$OUT/dmtp_compare.json" <<'EOF'
import json,re,sys
def toks(p):
    for ln in open(p):
        m=re.match(r"^\S+ (?:spec-)?gen:(.*)$",ln.strip())
        if m: return [int(x) for x in m.group(1).split()]
    return []
a,b=toks(sys.argv[1]),toks(sys.argv[2])
n=min(len(a),len(b)); first=next((i for i in range(n) if a[i]!=b[i]),None)
json.dump({"plain":len(a),"spec":len(b),"identical":a==b,"first_diff":first},open(sys.argv[3],"w"))
print(open(sys.argv[3]).read())
EOF
  ;;
*) echo "mode: golden | trace | dmtp | quality"; exit 2 ;;
esac
echo "$(date -u +%FT%TZ) done $MODE" >>"$LOG"
