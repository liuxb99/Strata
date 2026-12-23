# R4-04：Strata Monitor／Director 整合設計（設計稿，本輪不改主線）

原則：擴充既有元件，不另建管理系統。Monitor 只讀；所有會改變記憶體狀態的動作只能由 Director 在租約內發起，並留下收據。

```
監控（Monitor，唯讀） → 分析（census＋plan，唯讀） → 安全回收（Director 租約內呼叫 fbr_evict）
   → 實測驗證（vm_stat strict free，連續取樣） → H3 准入（Director 既有 preflight，門檻不變）
```

## 1. 既有元件與插入點

| 元件 | 位置 | 現況 | R4 擴充 |
|---|---|---|---|
| Strata Monitor 帳本 | liuxb99/strata `terminal/serve/server_parts/mac_memory_ledger.py`（main） | 已有 `fileBackedAssessment`，各欄位目前為 None／0、狀態 NOT_VERIFIED | 讀取最近一次 census／plan 結果檔（唯讀、有效期 10 分鐘），填入下列欄位；Monitor 自己不跑 census、不做回收 |
| Director 准入 | liuxb99/ai-movies-go `cmd/director-run/native_video_capacity_darwin.go` `nativeVideoCapacityPreflight`（branch research/director-private-owner-witness） | vm_stat strict free ≥ 2,373,718 頁、Strata `/health` 200、7836／7859 無監聽 | 在取得租約後、preflight 之前加入「回收步驟」；preflight 本身與門檻不變 |
| Director 租約 | 同 repo `native_video_lease.go` | capacity-one 租約、fence、10 分鐘逾時（R3-F7 已指出 SIGKILL 風險） | 收據寫進同一個租約 journal |
| mmh3 硬閘 | h3-speed-project `runtime.swift:524–536` | R3-F6：把 speculative 算進 free | **必須先修（R3 G4-1）**，否則 H3 端會比 Director 樂觀 |

## 2. Monitor 欄位對應

| `fileBackedAssessment` 欄位 | R4 的值 | 備註 |
|---|---|---|
| `totalBytes` | vm_stat File-backed | 不變 |
| `protectedBytes` | plan 的 P＋W 類 | Strata 模型、H3 checkpoint、受保護程序使用中的檔 |
| `cleanDiscardableBytes` | plan 的 C 類 | **只是候選**，UI 文字寫「候選，未保證」 |
| `needsWritebackBytes` | plan 的 D 類 | 有 dirty 頁，不動 |
| `unclassifiedBytes` | census `unattributed`＋M、B、O 類 | 需擁有者決定或未掃到 |
| `guaranteedReclaimableBytes` | 維持 0 | 只有實際回收後量到的 strict free 增量才算數，寫在 `reclaimAction` |
| `reclaimAction.guaranteedReleasedBytes` | 最近一次收據的 `strict_free_delta_gib` | 附收據 id、時間、租約 id |
| `status` | census 成功且 < 10 分鐘為 MEASURED，否則 NOT_VERIFIED | 過期一律降級 |

## 3. Director 准入流程（新增步驟 2–6，預設關閉：`DIRECTOR_FB_RECLAIM=1` 才啟用）

1. 取得 H3 租約（既有）。
2. 讀 vm_stat；strict free 已 ≥ 門檻 → 直接到第 7 步。
3. 前置守衛：pressure=1；過去 10 s swapouts 不變；Strata `/health` 200；7836／7859 無監聽（既有規則，先檢查以免白做）。任一不符 → `BLOCKED_SAFETY`，不回收。
4. 跑 `fbr_census`＋`fbr_plan.py`（唯讀，上限 180 s）。verdict 不是 `CANDIDATE_POOL_SUFFICIENT_PENDING_MEASURED_TRIAL` → `BLOCKED_INSUFFICIENT_POOL`，不回收，收據寫明缺多少與 M 類有多少（供你決定方案 B）。
5. 執行 `fbr_evict --execute --lease <租約 id> --budget-gib <缺口＋2>`；收據逐檔記錄。中止條件見 fbr_evict。
6. 驗證：之後 3 s 內連續 3 次 vm_stat strict free 皆 ≥ 門檻、swapouts 差 0、pressure=1、Strata `/health` 200。不符 → 釋放租約、收據記 `RECLAIM_INSUFFICIENT`，**不加壓、不重試第二輪**。
7. 既有 `nativeVideoCapacityPreflight`（不改），通過後立刻啟動 H3。
8. H3 結束後：記錄 H3 峰值、Strata 延遲、swap；收據關閉。

## 4. 收據格式（JSONL，附在租約 journal）

```json
{"type":"reclaim_receipt","lease":"…","started":"…Z","policy":"R4-A","threshold_bytes":38890995712,
 "before":{"strict_free":…,"file_backed":…,"swapouts":…,"pressure":1},
 "plan":{"candidate_bytes":…,"budget_bytes":…,"classes":{…},"census_sha256":"…"},
 "evict":{"files_invalidated":…,"mincore_freed_bytes":…,"stop":"BUDGET_REACHED","elapsed_s":…},
 "after":{"strict_free":…,"samples_ge_threshold":3,"swapouts_delta":0,"pressure_max":1,"strata_health":"200"},
 "verdict":"ADMIT|RECLAIM_INSUFFICIENT|BLOCKED_SAFETY|ABORT_PRESSURE|ABORT_NEW_SWAPOUT"}
```

## 5. 失敗處理與回滾

| 失敗 | 處理 |
|---|---|
| census 逾時／失敗 | 不回收，`BLOCKED_SAFETY`；Monitor 欄位降為 NOT_VERIFIED |
| 回收中 pressure 升高或出現 swapout | fbr_evict 立即停；Director 釋放租約；不啟動 H3 |
| 回收後仍未達門檻 | 釋放租約；不重試；收據列 M 類與 unattributed 供你決定 |
| H3 啟動後才發現回填過快 | 由 mmh3 動態 veto 與硬閘處理（既有），不在本流程內 |
| 功能回滾 | 移除 `DIRECTOR_FB_RECLAIM=1` 即回到現行行為；程式層 revert 單一 commit |
| 資料回滾 | 不需要：只丟 clean 快取。需要時依收據把檔案讀回快取 |

## 6. 不做的事

- 不把候選量算進可用量、不改 36.22 GiB、不改 vm_stat 讀法。
- 不在 Monitor 或 UI 提供「一鍵回收」；回收只有 Director 租約這一條入口。
- 不以 root 執行、不呼叫 purge、不對任何程序送訊號。
