# 06 Monitor 整合（沿用現有 HTTP Monitor，不新增工具）

## 1. API

| 端點 | 現況 | R2 |
|---|---|---|
| `GET /metrics?memory_ledger=1` | `memoryLedger`（vm_stat 分區）＋`nativeWeightReceipt`（`server.py:9766`，Nano 線） | 加 `memoryCensus`：最近一次 census 的**彙總**（§2），附 `ageS`。不在 GET 時跑 census（GET 必須便宜，10 s 快取的 ledger 照舊） |
| `POST /mac-memory/reclaim/plan` | 跑 census＋plan | 不變；回應多 `census` 彙總與 `coverage` |
| `POST /mac-memory/admission` | admission | `fileInUseBytes` 改由 manifest＋census 計算；ACTIVE 樣本給區間 |
| `POST /mac-memory/reclaim/run` | idle-AI＋檔案快取 | 回應多 `verdict`、`ledgerPhases`、`refill`、`ownerReleases`；舊鍵保留 |
| 新 `POST /mac-memory/census` | — | 唯讀，只跑 census（不 plan、不 evict），用同一把鎖與同一套呼叫者驗證。給小豆的驗收腳本與 UI「重新清點」按鈕 |

不提供：任意路徑、任意 PID、程序控制、檔案刪除、purge、sysctl。

## 2. `memoryCensus` 欄位

```jsonc
{
  "observedAt": "..", "ageS": 12, "sampleState": "QUIESCENT",
  "classes": [                                    // 每類一列，GiB 由前端換算
    {"class": "ACTIVE_MODEL", "residentBytes": .., "files": 3, "models": [
        {"name": "Nano MXFP4（兩分片）", "owner": "8080", "state": "ACTIVE", "residentBytes": .., "sizeBytes": ..},
        {"name": "DMTP5", "owner": "8080", "state": "ACTIVE", "residentBytes": ..},
        {"name": "Vision projector", "owner": "8080", "state": "ACTIVE_CLOSED", "residentBytes": ..}]},
    {"class": "IDLE_MODEL", "residentBytes": .., "files": 0, "models": [{"name": "Qwen4 35B（無擁有者）", "residentBytes": ..}]},
    {"class": "OTHER_ACTIVE", "residentBytes": .., "files": ..},
    {"class": "PROTECTED", ..}, {"class": "H3_WARM", ..}, {"class": "GENERAL_CACHE", ..},
    {"class": "DIRTY", ..}, {"class": "SYSTEM", ..}, {"class": "REGION_ONLY", ..}
  ],
  "candidates": {"bytes": .., "files": .., "top": [{"name": "…gguf", "kind": "IDLE_MODEL", "residentBytes": ..}]},
  "unattributed": {"lowBytes": .., "highBytes": ..},            // QUIESCENT 時 low==high
  "coverage": {"pidsReadable": .., "pidsTotal": .., "filesOpened": .., "filesSeen": .., "openErrors": ..,
               "regionOnlyBytes": .., "ratio": 0.80},
  "anonymous": {"ioAccelerator": .., "malloc": .., "other": .., "fileCowPrivate": ..},
  "notes": ["配置量與實體量不可相加", "工作中樣本：模型頁可能在 Wired，未歸因只給區間"]
}
```

## 3. 隱私與顯示規則

- 名稱來源優先序：manifest 的 `model` → Strata 模型登錄的顯示名 → 已知權重副檔名的**檔名**（不含資料夾）→ 其他一律只顯示類別與 `fileRef`。
- 隱私路徑（`fbr_path_private`）的檔永不顯示名稱，只進 `REGION_ONLY` 或覆蓋率。
- 不輸出 PID；只輸出程序類別（「8080」、「H3」、「受保護程序」、「其他程序」）。
- 前端（`web/app.js` 的 `renderTerminalMemoryLedger`，Nano 線 677；`reclaimPlanView` 976）新增一張「檔案頁歸屬」表：類別、GiB、狀態（現役／閒置／保護）、可回收；下方一行覆蓋率與未歸因區間；ACTIVE 樣本整張表加註「工作中：部分模型頁暫列 Wired」。
- 回收結果一行改為：`實際釋放 X GiB（REAL_RELEASE）／分類轉換 Y GiB（不是釋放）／被讀回 Z GiB`。

## 4. 成本

`memoryCensus` 只讀快取的 JSON；census 只在使用者按「重新清點」、plan、admission(census=true) 或 run 時跑，與現在一樣。
