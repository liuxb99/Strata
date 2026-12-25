# 03 Owner manifest：由資源擁有者宣告，census 負責量

原則：**誰持有，誰宣告；誰宣告，誰釋放。** Census 量實體駐留，不猜誰在用；Reclaim 只能動「無人擁有」或「擁有者自己宣告可放」的東西。這也解掉 c083dd9 的問題（vision projector 已關檔但仍依賴）。

## 1. 誰寫

| 擁有者 | 寫入點（最小改動） | 寫什麼 |
|---|---|---|
| Nano 引擎（8080） | `nc_engine.mm`：`load_gguf` 結束（第二分片 552、主檔 1142、DMTP 3022 之後）、S1/S2 區塊（1025–1080）結束、`native_multi_ready_gate`（5370）READY 時；之後在 slot 狀態轉換（工作 → 閒置、P1 bank Leased → Retiring → Free）時以 ≤1 Hz 更新 | 下列 §2 的 JSON；以 `write tmp + rename` 寫到引擎 log 同目錄的 `nc-mem-manifest.json`，並在 stderr 印一行 `[metal] mem-manifest sha=<sha256> bytes=<n>` 供 `nano_weight_receipt` 同法比對 |
| Strata server | `server_parts/nano_weight_receipt.py` 旁新增 `owner_manifest.py`：讀檔、驗 schema、驗 sha 與 stderr 那行一致、驗 pid 與 start time 是目前引擎 | 無（唯讀轉交 census 與 Monitor） |
| 其他程序（H3、ComfyUI、Ollama…） | 不改它們。沒有 manifest 的程序一律只按 census 規則（`OTHER_ACTIVE` 等） | — |

不走 stdin 控制線（`nc_engine.mm:4622` 只接 GEN 類命令，未知命令回 ERR；控制線有 admission 互斥，加查詢命令有干擾推理的風險）。

## 2. 格式 `strata.memowner/1`

```jsonc
{
  "schema": "strata.memowner/1",
  "owner": {"pid": 1234, "startSec": 1766620000, "startUsec": 12, "engine": "strata-nemochonk-serve-0", "port": 8080},
  "generatedAtNs": 0,                       // CLOCK_MONOTONIC
  "gpu": {"lastCommandCompletedNs": 0, "slotsBusy": 0, "residencySetCommitted": true,
          "currentAllocatedBytes": 0, "recommendedMaxWorkingSetBytes": 0},
  "resources": [
    {"id": "nano.shard1", "kind": "model_file", "model": "Nano MXFP4 1/2", "dev": 16777232, "ino": 123,
     "size": 0, "mapping": "shared-ro", "state": "ACTIVE",
     "noCopySpans": [[0, 0]],               // 被 Metal no-copy buffer 涵蓋的頁對齊區間（S1 後 56 段）
     "releasable": [], "releasedAtLoad": {"bytes": 0, "method": "msync_invalidate", "verifiedByMincore": true}},
    {"id": "nano.dmtp5", "kind": "model_file", "state": "ACTIVE", "...": "..."},
    {"id": "nano.vision.proj", "kind": "model_file", "state": "ACTIVE_CLOSED", "...": "載入後關檔但仍依賴"},
    {"id": "nano.sec1", "kind": "gpu_shared", "bytes": 0, "role": "trunk_copy", "state": "ACTIVE"},
    {"id": "nano.kv.slot0", "kind": "gpu_private", "bytes": 0, "role": "kv_q4", "state": "ACTIVE"},
    {"id": "nano.p1.bank2", "kind": "gpu_private", "bytes": 0, "role": "prefill_bank", "state": "RETIRING",
     "release": {"method": "release_buffer|purgeable_empty", "fenceCompleted": true}},
    {"id": "nano.vision.staging", "kind": "gpu_shared", "bytes": 0, "role": "vision_lease", "state": "FREE"}
  ],
  "notes": "配置量與映射量不可相加；實體量由 census 量"
}
```

狀態：`ACTIVE`（服務中，永不動）／`ACTIVE_CLOSED`（檔已關、仍依賴）／`IDLE`（擁有者還持有，但宣告可放，且宣告了 `releasable` 範圍或 `release.method`）／`RETIRING`（正在退）／`FREE`（已放）／`POISON`（狀態不明：**一律當 ACTIVE**）。

## 3. 驗證規則（server 端，fail-closed）

1. `owner.pid` 存活且 `start` 與 `fbr_procs` 看到的一致；否則整份 manifest 作廢，所有它宣告過的檔按 c083dd9 後備規則保護。
2. 每個 `model_file` 的 `(dev,ino,size)` 必須與 census 看到的映射一致；不一致 → 該資源 `POISON`。
3. `releasable` 範圍必須頁對齊、在檔內、與 `noCopySpans` 不相交（沿用 `nc_mxfp4_ranges.hpp` 的 `uncovered()` 邏輯與 20,000 例 oracle 測試）。
4. manifest 超過 10 s 沒更新而 GPU 狀態是工作中 → 樣本標 `ACTIVE`（見 02 §4），不給點值。
5. manifest 只能**收緊**保護，不能放寬：它不能把別的程序的檔宣告成可放。

## 4. 它換來什麼

- Monitor 能顯示「8080 Nano MXFP4：兩分片 44.64 GiB 常駐（唯讀映射）、DMTP 1.0、vision projector …」，名稱來自 manifest，不來自路徑。
- `nano_weight_receipt` 的 `weightPhysicalResidentBytes` 由 census 依 manifest 的 (dev,ino) 填入（S0），`weightDuplicatePhysicalBytes` 由 `cow` 行與 `sec1` 與來源頁重疊計算：S2 之後應為 0（S2 已實測 5,446,615,040→0）。
- Reclaim 知道 vision projector 不能動，不必再保護整個資料夾。
- P1 的 bank 退場、vision staging 釋放有收據可對帳（07）。
