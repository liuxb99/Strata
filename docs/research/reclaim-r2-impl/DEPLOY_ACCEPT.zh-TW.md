# Reclaim R2：部署與 A/B 驗收步驟（給在 Mac Studio 上執行的人）

使用者 2026-12-25 13:14（台北）選「部署並驗收」。本文件是步驟；Claude 沒有在 Mac 上執行任何東西。
部署對象是 Nano 線分支 `impl/filebacked-census-reclaim-r2-nano-census-20261225`（2026-12-25 更新：含小豆的測試檔專用防護 f670537 與 Census v2；起點 `95f497a`，S1/S2 已驗收版本）。main 線同內容分支 `impl/filebacked-census-reclaim-r2-20261225` 只供審查，不部署。

**不做的事：** 不刪模型檔、不 purge、不改 sysctl、不送任意 PID 信號、不下載權重、不動 main。A/B 只動本文件自己建立的測試檔（fixture）。

## 0. 停止條件（任何一步出現就停，走 §6 回滾）

- `kern.memorystatus_vm_pressure_level` ≠ 1，或 `vm_stat` 的 Swapouts 增加
- 8080 `/slots` 不是 4 槽 262144、或任何請求出錯
- 回執裁決出現 `OVER_BUDGET`
- 測試檔以外的檔被失效（看 `receipts/*-files.jsonl` 的 `path`）

## 1. 部署前（唯讀，M0）

1. 記錄現役 8080 server 程式所在 checkout 的 `git rev-parse HEAD`、`git status --short`。
2. 記錄 `~/Library/Application Support/Strata/fbr/protect.json`（去掉路徑也可，只要知道有哪些鍵）與 `learned.json` 筆數。
3. `GET /slots`、`GET /metrics`、`vm_stat`、`sysctl vm.swapusage kern.memorystatus_vm_pressure_level` 各一份。
4. 確認四槽閒置、沒有 H3、沒有 vision 工作。

判斷能否直接部署：
- 現役 HEAD 是 `95f497a` → 直接 checkout 分支 `impl/filebacked-census-reclaim-r2-nano-20261225`。
- 現役 HEAD 是 `95f497a` 的後代 → `git diff 95f497a HEAD -- terminal/serve/server.py terminal/serve/server_parts terminal/serve/fbr` 若為空，把分支上 `95f497a` 之後的所有 commit（`git log 95f497a..<分支>`）依序 cherry-pick 到現役 HEAD 的新分支；若不為空，**停，回報差異**。
- 其他情況：停，回報 HEAD。

## 2. 部署前的離線檢查

```sh
cd <strata checkout>
python3 -m pytest -q terminal/serve/test_reclaim_verdict.py terminal/serve/test_mac_filebacked_reclaim.py \
  terminal/serve/test_mac_memory_admission.py terminal/serve/test_idle_ai_reclaim.py \
  terminal/serve/test_reclaim_fixture_scope.py terminal/serve/test_memory_census.py
node --test app/host/tests/terminal-memory-census.test.mjs
clang -std=gnu11 -O2 -Wall -Wextra -Werror -o /tmp/fbr_evict terminal/serve/fbr/fbr_evict.c
clang -O2 -Wall -o /tmp/fbr_census terminal/serve/fbr/fbr_census.c
clang -std=gnu11 -Wall -Wextra -Werror -o /tmp/test_fbr_window terminal/serve/fbr/test_fbr_window.c && /tmp/test_fbr_window
```

雲端（Linux）已過：相關 60 項（Nano 線另有 1 項 `test_nano_monitor_memory_opt_in…` 在原本 `95f497a` 上就失敗，因為 memoryLedger 只在 macOS 回傳，在 Mac 上應該會過）。Mac 上第一次呼叫 Reclaim 時，`fbr_evict`／`fbr_census` 會依原始碼 hash 自動重新編譯。

## 3. 部署（重啟 8080 前端），同時順便量 A6「分類轉換」

`server.py` 與新模組要重啟 8080 前端才生效；8080 會重新載入同一個引擎與模型（12-25 S1/S2 維護恢復約 37 s）。用目前正式 8080 的重啟方式，不改任何引擎參數。

重啟期間 1 Hz 記帳本（給 A6 用，唯讀）：

```sh
P=$(ls -t ~/Library/Application\ Support/Strata/fbr/bin/fbr_procs-* | grep -v '\.tmp$' | head -1)
( for i in $(seq 1 240); do "$P" | head -1 >> ~/r2-a6-ledger.jsonl; sleep 1; done ) &
# 然後重啟 8080，等 READY
```

重啟後確認：`/slots` 四槽 262144、`/metrics` 正常、壓力 1、Swapouts 不變。

A6 判定（離線）：

```sh
cd <strata checkout>/terminal/serve/server_parts
python3 -I -c 'import json,sys,reclaim_verdict as V
L=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
fb=[x["file_backed_gib"] for x in L]; i,j=fb.index(max(fb)),fb.index(min(fb))
a,b=(L[i],L[j]) if i<j else (L[j],L[i])
print(json.dumps(V.verdict(a,b,"T2"),indent=1))' ~/r2-a6-ledger.jsonl
```

PASS：File-backed 有數十 GiB 擺動時判 `CLASSIFICATION_SHIFT`，`realReleaseBytes` 絕對值 < 1 GiB。沒有擺動時記「未觸發」。

## 4. 冒煙測試（不放任何東西）

```sh
H='Content-Type: application/json'; A='Authorization: Bearer <API key，若有>'
curl -s -H "$H" -H "$A" -d '{"confirm":"RECLAIM_IDLE_AI_AND_CLEAN_FILE_CACHE","goal":"control"}' http://127.0.0.1:8080/mac-memory/reclaim/run > ~/r2-smoke.json
```

PASS：HTTP 200、`verdictR2.verdict == "CONTROL"`、`fileCache.stop == "CONTROL_NO_RELEASE"`、`programs == []`。60 s 後：

```sh
R=$(python3 -c 'import json;print(json.load(open("'$HOME'/r2-smoke.json"))["receipt"])')
curl -s -H "$H" -H "$A" -d "{\"receipt\":\"$R\",\"phase\":\"T3_60\"}" http://127.0.0.1:8080/mac-memory/reclaim/finalize
```

PASS：200、`final: true`、`verdict: CONTROL`。

## 4b. 唯讀清點一次（A5）

Monitor 按「Count file cache」，或：

```sh
curl -s -H "$H" -H "$A" -d '{}' http://127.0.0.1:8080/mac-memory/census > ~/r2-census.json
```

PASS：200、`classes` 有現役模型（兩分片＋DMTP 檔名、擁有者 Strata）、`coverage` 有 programsDenied／openErrors／regionOnlyBytes、`unattributed` 有區間；全程壓力 1、Swapout 不變。記下 `elapsed`（census.jsonl 的 summary `elapsed_s`）與未歸因區間，和 E0 的 13.446 GiB 比較。另在清點前後量一次自建 2 GiB 對照檔的駐留（A1），確認清點本身不丟別人的快取。

## 5. A/B 驗收（M5：C T C T，只用驗收模式動測試檔）

用小豆的防護（f670537）：只有啟動 8080 前端時設定 `STRATA_FBR_ACCEPTANCE_ONLY=1`，Reclaim 才會只動私有 manifest 指定的那一個檔；manifest 缺失、身分不符、檔被占用或不止一筆時一律不回收。

```sh
N=$(LC_ALL=C tr -dc 'A-Za-z0-9' < /dev/urandom | head -c 16)
D=~/Movies/strata-r2-fixture-$N; F=$D/r2-fixture-4g.bin
mkdir -m 700 "$D" && touch "$D/.metadata_never_index"          # 不讓 Spotlight 去讀它
(umask 077; dd if=/dev/urandom of="$F" bs=1m count=4096) && sync
FH=~/Library/Application\ Support/Strata/fbr
python3 -I - "$F" "$FH/acceptance-fixture.json" <<'PY'
import json, os, sys
st = os.stat(sys.argv[1])
d = {"path": sys.argv[1], "dev": st.st_dev, "ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
fd = os.open(sys.argv[2], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
os.write(fd, json.dumps(d).encode()); os.close(fd)
PY
```

然後用 `STRATA_FBR_ACCEPTANCE_ONLY=1` 重啟 8080 前端（同 §3 的方式），確認四槽正常。每臂：

```sh
prep() { cat "$F" > /dev/null; sleep 300; }                     # 讀滿、靜置 5 分鐘
arm() {  # $1 = control | all
  curl -s -H "$H" -H "$A" -d "{\"confirm\":\"RECLAIM_IDLE_AI_AND_CLEAN_FILE_CACHE\",\"goal\":\"$1\",\"budgetBytes\":4294967296,\"releasePrograms\":false}" \
    http://127.0.0.1:8080/mac-memory/reclaim/run | tee -a ~/r2-ab-runs.jsonl | python3 -c 'import json,sys;print(json.load(sys.stdin)["receipt"])'
}
fin() { sleep 305; curl -s -H "$H" -H "$A" -d "{\"receipt\":\"$1\",\"phase\":\"T3_300\"}" http://127.0.0.1:8080/mac-memory/reclaim/finalize | tee -a ~/r2-ab-final.jsonl; }
prep; curl -s -H "$H" -H "$A" -d '{}' http://127.0.0.1:8080/mac-memory/reclaim/plan | python3 -c 'import json,sys;j=json.load(sys.stdin);print(j["candidateBytes"],j["topCandidates"])'
# 必須只有 r2-fixture-4g.bin、candidateBytes 約 4294967296；否則停
C1=$(arm control); fin "$C1"
prep; T1=$(arm all);     fin "$T1"
prep; C2=$(arm control); fin "$C2"
prep; T2=$(arm all);     fin "$T2"
R=~/Library/Application\ Support/Strata/fbr/receipts
python3 -I terminal/serve/fbr/fbr_ab.py --pair "$R/$C1" "$R/$T1" --pair "$R/$C2" "$R/$T2"
```

每個回執的 run 結果要有 `"acceptanceOnly": true`；每個 T 臂的 `-files` 回執只能有測試檔。全程約 45 分鐘。

| 項目 | PASS |
|---|---|
| A7 真實釋放 | `fbr_ab.py` 印 `REAL_RELEASE`，兩對效果都 > 0，中位數接近 4 GiB（記實際值） |
| A11 預算 | 每個 T 臂 `windowResidencyDropBytes` ≤ 4 GiB＋16 KiB |
| A9 推理延遲（選做） | 每個 T 臂前後各送一次 8-token 請求（四槽閒置時），TTFT 與 decode tok/s 變化 ≤ ±10% |
| A10 現役權重不受影響 | 全程 `/slots` 四槽、沒有請求錯誤；S1/S2 的四路短問題 API message SHA 與部署前一致 |
| A8 容量（選做，只在 strict free ≥ 16 GiB 時） | T 與 C 臂後各跑 `fbr_alloc_probe --target-gib 8 --keep-free-gib 8`，T 比 C 多配到的量與 A7 效果相差 ≤ 1 GiB |

**結束時一定要做：** 刪除 `acceptance-fixture.json` 與 `$D`（本步驟自己建的檔），**拿掉 `STRATA_FBR_ACCEPTANCE_ONLY` 再重啟 8080 前端一次**，確認四槽正常。否則正式 Reclaim 只會動那個已刪的測試檔（也就是什麼都不放）。

## 6. 回滾

把 8080 server checkout 切回 §1 記錄的 HEAD，用同樣方式重啟 8080，確認 `/slots` 四槽 262144。回執與 fixture 以外沒有任何資料要復原；MS_INVALIDATE 只丟乾淨快取，內容不變。

## 7. 回傳給 Claude

- §1 的 HEAD 與部署方式（直接 checkout 或 cherry-pick 後的 SHA）
- §2 測試與編譯結果
- `~/r2-a6-ledger.jsonl`（或 A6 判定輸出）、`~/r2-smoke.json`、`~/r2-census.json`、`~/r2-ab-runs.jsonl`、`~/r2-ab-final.jsonl`、`fbr_ab.py` 輸出
- 四個 T 臂的 `-files` 回執（可去掉路徑，只留 fixture 檔名）
- 任何停止條件發生的時間與當時的 `vm_stat`
