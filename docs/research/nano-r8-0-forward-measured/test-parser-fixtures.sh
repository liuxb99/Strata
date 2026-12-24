#!/bin/bash
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"
p="$d/parse-x0.mjs";f="$d/fixtures"
check(){ node "$p" --stdout "$1" --stderr "$2" --mode timing --max-t 8 --iters 2 --arm off >/dev/null 2>&1; }
check "$f/stdout" "$f/stderr"
for x in stderr-duplicate stderr-bad-status;do if check "$f/stdout" "$f/$x";then echo "UNEXPECTED_ACCEPT $x";exit 1;fi;done
for x in stdout-arm-mismatch stdout-bad-parity stdout-bad-argmax;do if check "$f/$x" "$f/stderr";then echo "UNEXPECTED_ACCEPT $x";exit 1;fi;done
echo 'PASS synthetic positive, five negative controls rejected. NOT GPU.'
