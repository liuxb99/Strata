#!/bin/bash
set -eu
root="$HOME/AI/Strata-metal-multislot-df2"
u=$(id -u)
restore(){ if [ -n "${testpid:-}" ]; then kill "$testpid" 2>/dev/null || true; wait "$testpid" 2>/dev/null || true; fi; launchctl bootstrap gui/$u "$HOME/Library/LaunchAgents/com.strata.server.plist" || true; for i in {1..120}; do if curl -fsS --max-time 2 http://127.0.0.1:8080/v1/models | grep -q loaded; then launchctl bootstrap gui/$u "$HOME/Library/LaunchAgents/com.cyliu99.strata.health.plist" || true; echo PRODUCTION_RESTORED; return; fi; sleep 2; done; echo PRODUCTION_RESTORE_TIMEOUT; }
trap restore EXIT
trap 'exit 130' INT TERM
launchctl bootout gui/$u/com.cyliu99.strata.health || true
launchctl bootout gui/$u/com.strata.server
for i in {1..30}; do if ! pgrep -f 'Strata-v0.2.23-q4-native/build-metal-native/strata' >/dev/null; then break; fi; sleep 1; done
if pgrep -f 'Strata-v0.2.23-q4-native/build-metal-native/strata' >/dev/null; then echo OLD_ENGINE_STILL_RUNNING; exit 1; fi
cd "$HOME/AI/Strata"
STRATA_DF2_STATS=1 STRATA_METAL_DUAL_DF2=1 "$HOME/AI/Strata/.venv/bin/python" "$root/terminal/serve/server.py" --engine strata --config "$root/evidence/dual-smoke-config.json" --host 127.0.0.1 --port 18080 > "$root/evidence/dual-launch.log" 2>&1 &
testpid=$!
for i in {1..90}; do kill -0 "$testpid" || exit 1; if curl -fsS --max-time 2 http://127.0.0.1:18080/v1/models > "$root/evidence/dual-models.json" && grep -q 'loaded' "$root/evidence/dual-models.json"; then echo READY; break; fi; sleep 2; done
python3 - "$root" <<'PY'
import concurrent.futures,urllib.request,json,sys,pathlib
root=pathlib.Path(sys.argv[1]); model=json.load(open(root/'evidence/dual-models.json'))['data'][0]['id']
def run(i):
 p={'model':model,'messages':[{'role':'user','content':['Explain binary search in English.','用繁體中文解釋水循環。'][i]}],'max_tokens':64,'temperature':0,'stream':False}
 r=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',data=json.dumps(p).encode(),headers={'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=120))
with concurrent.futures.ThreadPoolExecutor(2) as e:
 for i,r in enumerate(e.map(run,range(2))): (root/f'evidence/dual-response-{i}.json').write_text(json.dumps(r,ensure_ascii=False)); print(i,r.get('usage'))
PY
