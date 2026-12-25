# 05 Reclaim R2：授權、目標、回執、裁決

## 1. 授權（不新增權限，只收緊）

沿用現有閘門：`/mac-memory/*` 只接受 Strata 自己的頁面＋API key 或本機／tailnet（`server.py` 的 `_own_page`＋`_reclaim_caller`、`caller_allowed`）；`confirm` 字串；plan 120 s TTL；一次 plan 一次回收；壓力必須 normal。依 12-23 使用者決定，**正式 Reclaim 不依賴 Director lease**；lease 只是回執的識別碼。

R2 新增的限制：

1. 每個目標都要有 `targetKind`：`UNOWNED_FILE`（C 類，外部 MS_INVALIDATE）或 `OWNER_RELEASE`（請 owner 釋放它自己宣告的 IDLE/RETIRING 資源）。沒有第三種。
2. `OWNER_RELEASE` 只送訊號，不代為動手。8080 的訊號是在 manifest 旁放一個 `nc-mem-release-request.json`（resourceId、planId、截止時間）；引擎在下一個**閒置點**（無 slot 工作、無 vision lease、fence 完成）才處理，處理結果寫進下一版 manifest 的 `releasedAt*`。引擎可以拒絕（`REFUSED_BUSY`、`REFUSED_POLICY`）。
3. 預算逐窗口扣（併入 `d8d1dd1`）：每窗口 ≤1 GiB，剩餘不足一頁即停。
4. 每窗口重查：壓力、swapout、檔身分（dev/ino/size/mtime）、modified、映射者（每 15 s 或每 4 GiB 重掃，現行邏輯）。
5. 現役權重、`ACTIVE_CLOSED`、`DIRTY`、`REGION_ONLY`、`SYSTEM`、別人映射或開啟的檔：計畫階段排除，執行階段再擋一次。

## 2. 執行階段與量測點

| 階段 | 時間 | 量什麼 |
|---|---|---|
| T0 前 | 執行前 30 s，1 Hz | 宿主帳本（全部桶）、8080 footprint／wired、`currentAllocatedSize`（manifest）、swapouts、compressions、decompressions、壓力、推理探針一次（見 §4） |
| T1 執行中 | 每個窗口 | 窗口前後 mincore、宿主帳本 |
| T2 剛結束 | 結束後 1 s | 同 T0 |
| T3 穩定後 | 結束後 60 s 與 300 s（各 30 s 視窗取中位數） | 同 T0；**並對 T1 動過的每個檔再量一次 mincore**（看是否被讀回） |

## 3. 回執格式 `strata.reclaim-receipt/2`（JSONL，舊 `reclaim_observation` 能讀的行保持不變）

```jsonc
{"type":"receipt_start","schema":"strata.reclaim-receipt/2","planId":"..","lease":"..","goal":"h3|all|owner",
 "requestedBytes":N,"controlRun":false}
{"type":"vm","tag":"evict_before", ... 既有 ...}                 // 舊讀者繼續可用
{"type":"ledger","phase":"T0|T2|T3_60|T3_300","sampleState":"QUIESCENT|ACTIVE",
 "totalBytes":..,"strictFreeBytes":..,"speculativeBytes":..,"fileBackedBytes":..,"anonymousBytes":..,"wiredBytes":..,
 "compressorBytes":..,"otherBytes":..,"occupiedBytes":..,"swapouts":..,"compressions":..,"pressure":1,
 "owner":{"footprintBytes":..,"wiredBytes":..,"metalAllocatedBytes":..}}
{"type":"window","targetKind":"UNOWNED_FILE","fileRef":"h:3fa2…","class":"IDLE_MODEL","offset":..,"length":..,
 "residentBefore":..,"residentAfter":..,"modifiedBefore":0,"ms":..}
{"type":"owner_release","resourceId":"nano.p1.bank2","method":"purgeable_empty","result":"DONE|REFUSED_BUSY",
 "bytes":..}
{"type":"refill","fileRef":"h:3fa2…","residentAtT3":..}           // T3 再量
{"type":"probe","phase":"T0|T3_60","ttftMs":..,"decodeTokPerS":..,"ok":true}
{"type":"vm","tag":"evict_after", ... 既有 ...}
{"type":"evict_end", ... 既有 ...}
{"type":"verdict", ... 見 §5 ...}
```

`fileRef` 是 `sha256(dev:ino:boot-session)` 前 12 碼，HTTP 與 UI 只看得到它和模型名；完整路徑只在 Mac 本機的回執檔。

## 4. 推理延遲探針

沿用 `fbr_h3_measure.py --chat-probe`：只在 `/slots` 全部閒置時送一個固定 8-token 請求，記 TTFT 與 decode tok/s。T0 與 T3_60 各一次；Δ 超過 ±10% 或任一次失敗 → `LATENCY_REGRESSION`，回執照記，不吞。

## 5. 裁決（只看量到的，不看估算）

定義（全部用 T0 與 T3 的中位數，不用 T2 的瞬間值）：

```
O        = total − strictFree − speculative                      （跨分類不變）
real     = −ΔO(T0→T3_300)
shift    = Σ|Δ各桶| − |ΔO|                                      （同一批頁換了桶）
refilled = Σ residentAtT3（動過的檔）
```

判定順序與 `reference/census_r2_ref.py` 的 `verdict()` 相同（16 個驗收案例在 `reference/test_census_r2_ref.py`）：

| 順序 | 裁決 | 條件 |
|---|---|---|
| 1 | `NOT_VERIFIED` | 壓力或任一階段缺值 |
| 2 | `OVER_BUDGET` | 窗口減少量 > requestedBytes + 1 頁（12-24 事故型） |
| 3 | `CLASSIFICATION_SHIFT` | 沒有動任何目標，但 `shift ≥ 1 GiB` 且 `|real| < max(1 GiB, shift/20)`（例：File-backed −45.57、Wired +64.73、Free −0.49） |
| 3 | `NO_SAFE_TARGET` | 沒有動任何目標；0 GiB；HTTP 200 |
| 4 | `NOT_VERIFIED` | 執行中壓力離開 normal |
| 5 | `REFILLED` | T3_300 時被讀回 ≥ 已動量的 50% |
| 6 | `PAID_BY_COMPRESSION` | free 增加，但 Δswapouts > 0 或 Δcompressor ≥ free 增量的一半 |
| 7 | `CLASSIFICATION_SHIFT` | 動了目標，但 `real < max(256 MiB, 已動量/2)` 且 `shift ≥ 1 GiB`（例：P1 bank 宣告 3 GiB、O 只降 0.1） |
| 7 | `NOT_VERIFIED` | 動了目標，`real` 太小且沒有明顯換桶 |
| 8 | `PAID_BY_COMPRESSION` | Δcompressor > 256 MiB |
| 9 | `REAL_RELEASE_SINGLE` | 單次正式執行，條件都過；**不算驗收**，Monitor 標「待對照」 |
| 10 | `REAL_RELEASE` | 再加 §6 的 A/B：至少 2 對，每一對效果都 > 0 |

`releasedBytes`（舊欄位）保留但改名語意：`windowResidencyDropBytes`。Monitor 的大數字只顯示 `real`，並附裁決字。

## 6. 同條件 A/B（差中差）

單次 before/after 無法排除背景（Spotlight、Time Machine、別的程序退出；12-23 Free 自行回升 6.45 GiB 就是例子）。

- 每輪做 `C T C T`（C＝控制：同樣跑 census＋plan＋所有量測，但 `budget=0`；T＝實際回收），間隔 ≥ 5 min，同一個 8080 狀態（四槽閒置、無 H3、無 vision）。
- 效果 = median(real_T) − median(real_C)；報告中位數與 min–max。至少 2 對；若兩對效果正負不同，判 `NOT_VERIFIED`。
- H3 容量的證據另用 `fbr_alloc_probe --target-gib N`（已有）：T 與 C 之後各跑一次，比較「不觸發 swapout、壓力保持 1 下能配到多少」。**這是唯一能說「可用容量增加」的量測**，admission 模型只是預測。
