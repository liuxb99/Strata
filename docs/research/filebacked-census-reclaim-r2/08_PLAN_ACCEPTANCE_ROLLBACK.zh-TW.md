# 08 優先序、最小修改位置、驗收矩陣、回滾

所有實作都在新的實作分支（不是 main），預設關閉，預設路徑與現行位元相同（AGENTS.md：新功能 opt-in、預設不變）。

## 1. 優先序

| 順位 | 項目 | 為什麼先做 | 最小修改位置 | 規模 | 依賴 |
|---|---|---|---|---|---|
| R2-0 | **先把兩個已驗但未合入的修正帶進實作分支**：逐窗口預算 `d8d1dd1`、保護 Strata 模型檔 `c083dd9` | 兩個都是已發生的事故（多掉 29.81 GiB、誤掉 0.84 GiB）；main `3066cd0` 兩個都沒有 | `fbr/fbr_evict.c`、`fbr/fbr_window.h`、`fbr/fbr_plan.py`、`mac_filebacked_reclaim.py` | cherry-pick | 小豆先回報現役 Monitor 跑哪個 commit（M0） |
| R2-1 | **跨分類不變的回執裁決**（05） | 不改任何回收行為，只改「怎麼判成功」；立刻能把「File-backed 變 Wired」判成 `CLASSIFICATION_SHIFT` | `mac_filebacked_reclaim.py:113` `reclaim_observation` 旁加 `verdict_r2`（移植 `reference/census_r2_ref.py`）；`:458` `run_all` 記 T0 中位數；新 `POST /mac-memory/reclaim/finalize` 由呼叫端在 60 s／300 s 後補 T3（不加背景執行緒，維持「Monitor 不常駐輪詢」） | Python ~120 行＋測試 | 無 |
| R2-2 | **Census v2 欄位**（02） | 把未歸因 13.446 GiB 拆開：系統檔、打不開的檔、COW 副本、匿名彙總 | `fbr_common.h:114` `fbr_scan_processes` 多存 region 欄位；`fbr_census.c:145` 第二輪 region 不再丟系統路徑（只量不收）、隱私路徑改記 REGION_ONLY；`:215` summary 加 `sample_state`、區間、覆蓋率 | C ~150 行 | 無 |
| R2-3 | **分類 R2 與宿主帳本**（02 §3–4） | 用一張不重複的表餵 Monitor 與 admission | `fbr_plan.py:44` `classify`、`:69` `plan`（舊字母保留）；`mac_memory_admission.py:56` `fileInUseBytes` 改吃 ledger | Python ~100 行 | R2-2 |
| R2-4 | **Owner manifest**（03） | 唯一能可靠分出「現役模型／已關檔仍依賴／閒置」的來源；同時填 S0 的 `weightPhysicalResidentBytes` | Nano 線 `nc_engine.mm`：`load_gguf` 結束、S1/S2 區塊結束（~1080）、READY（5370）、slot 工作↔閒置；`NC_MEM_MANIFEST=1` 才寫。Server：新 `server_parts/owner_manifest.py`，在 `server.py:1252` 讀 `nano_weight_receipt` 的同一處讀 manifest | C++ ~80 行、Python ~80 行 | 無（可與 R2-2 並行） |
| R2-5 | **Monitor 顯示**（06） | 使用者看得到每類 GiB、模型名、覆蓋率 | Nano 線 `server.py:9766` 的 `memory_ledger=1` 分支加 `memoryCensus`；`web/app.js:677` `renderTerminalMemoryLedger`、`:976` `reclaimPlanView` | Python ~40、JS ~120 | R2-3 |
| R2-6 | **OWNER_RELEASE**（05 §1、07 §2） | P1 退場 bank、vision staging 的真實釋放 | 引擎讀 `nc-mem-release-request.json`，只在閒置點處理；P1 `Retiring→Free` 呼叫 release 或 purgeable Empty | C++ ~60 行 | R2-4、E-W3、P1 動態版 |
| R2-7 | **預防汙染**：模型取得／搬移／校驗工具用 `F_NOCACHE` | 不讓「複製來源頁」變成下一批未歸因快取 | 取得與校驗模型檔的程式（實作時再定位，本輪未逐一審） | 小 | 無 |

不做：任意 PID 終止、全系統 purge、重啟、刪除模型檔、走家目錄、降低任何准入閘門。

## 2. 資料格式一覽

| 名稱 | 檔／欄位 | 定義於 |
|---|---|---|
| `strata.memcensus/2` | `fbr_census` stdout（JSONL） | 02 §6 |
| `strata.memowner/1` | 引擎 log 同目錄 `nc-mem-manifest.json` | 03 §2 |
| `strata.reclaim-receipt/2` | `<fbr home>/receipts/*.jsonl` | 05 §3 |
| `memoryCensus` | `GET /metrics?memory_ledger=1` | 06 §2 |

全部向下相容：舊讀者忽略新 `type`／新鍵。

## 3. 已知限制

1. `mincore` 分不出 wired；工作中樣本只能給區間（02 §4）。
2. 其他使用者與 root 程序（E0：242 個）看不到 region；不開 root 就只能列為覆蓋缺口。
3. 無法從 userland 列舉「沒有人映射、也不在任何名單上」的 UBC 檔；這部分永遠是未歸因，只能靠 Spotlight、learned、模型登錄縮小。
4. Metal 何時釘住／放開頁、no-copy 範圍被斷開 pmap 後 GPU 的行為，Apple 未公開；R2 只在「不被 no-copy 涵蓋」的範圍動手（沿用 S2 規則）。
5. 背景變動（Spotlight、Time Machine、其他程序）會讓單次 before/after 失真；所以驗收一定要 A/B。
6. Nano 線與 main 分歧 1813／50 commits；Monitor 與引擎修改必須在 Nano 線做，census／Reclaim 修改兩線可共用（兩線 `terminal/serve/fbr` 位元相同）。

## 4. 驗收矩陣（可重現）

「此處」＝雲端 CPU，無 Mac；「Mac」＝小豆在 Mac Studio。每列的 PASS 條件事先寫定。

| # | 驗什麼 | 在哪 | 怎麼做 | PASS |
|---|---|---|---|---|
| A0 | 參考帳本與裁決 | 此處（已做） | `python3 -I reference/test_census_r2_ref.py` | 16/16 |
| A1 | census 是唯讀（E-W5） | Mac | 建 2 GiB 對照檔讀滿；連跑 census 兩次；前後 mincore 對照檔、宿主帳本 | 對照檔駐留不變；O 變化 < 256 MiB；swapout 0 |
| A2 | 去重 | Mac | 硬連結、firmlink 路徑、APFS clone 各一個 1 GiB 測試檔，全部讀滿 | 硬連結與 firmlink 算一次、clone 算兩次 |
| A3 | 靜止判定（E-W1） | Mac | 8080 送一次短請求後 1 Hz 記 120 s：vm_stat 與兩分片 mincore（S0 audit 已有） | 找到 Wired 回落時間 τ；QUIESCENT 門檻設為 τ＋1 s |
| A4 | 每程序 wired（E-W2） | Mac | 同 A3，加 `ri_wired_size`（fbr_procs） | 記錄是否 ≈ 宿主 ΔWired；決定 02 §4 能否用它 |
| A5 | 覆蓋率 | Mac | census v2 唯讀跑一次（QUIESCENT） | 輸出 `systemMeasuredBytes`、`regionOnlyBytes`、未歸因點值；未歸因 < E0 的 13.446 GiB（若不降，照實記） |
| A6 | 分類轉換自動判定 | Mac | 下一次例行維護恢復時 1 Hz 記帳本（不額外重啟） | 自動判 `CLASSIFICATION_SHIFT`，real 接近 0 |
| A7 | 真實釋放與差中差 | Mac | 由測試自己建立 4 GiB fixture（不用使用者檔），`C T C T`，間隔 5 min | 兩對效果皆 > 0；`REAL_RELEASE`；T3_300 不被讀回 |
| A8 | 容量（不是估算） | Mac | A7 每個臂後 `fbr_alloc_probe --target-gib 8 --keep-free-gib 8` | T 臂可配量 − C 臂可配量 ≈ A7 效果（±1 GiB），全程壓力 1、swapout 0 |
| A9 | 推理延遲 | Mac | A7 每個 T0／T3_60 各一次 8-token 探針 | TTFT、decode tok/s 變化 ≤ ±10% |
| A10 | 現役權重不被動 | Mac | A7 前後 mincore 兩分片＋DMTP＋vision projector | 駐留不降；4 路短問題 API message SHA 與前相同（沿用 S1/S2 的 30 例） |
| A11 | 預算 | Mac | fixture 8 GiB、預算 1 GiB | 窗口減少量 ≤ 1 GiB＋1 頁；否則 `OVER_BUDGET` |
| A12 | purgeable Empty（E-W3） | Mac | 獨立小程式（不是 8080）配 4 GiB Metal buffer、寫滿、加入 residency set、設 Empty | 記錄 O 是否下降與時間；決定 R2-6 用哪個方法 |
| A13 | Monitor 不洩漏 | 此處＋Mac | `GET /metrics?memory_ledger=1` 回應掃描 `/`、PID | 回應中無路徑、無 PID |

## 5. 回滾

| 層 | 怎麼回 |
|---|---|
| 引擎 manifest | 不設 `NC_MEM_MANIFEST`（預設不設）即與現行位元相同；或回到現役 binary |
| census v2 | `fbr_census` 以原始碼 hash 快取二進位（`_binary()`）；回到舊原始碼即回到舊二進位；新欄位舊讀者忽略 |
| 分類／裁決 | `protect.json` 加 `"census_v2": false` 時走舊 `classify`；舊回執行保留 |
| Monitor | `memoryCensus` 為新鍵，前端缺鍵時不顯示表；回退 app.js 即可 |
| 資料 | 不改 learned.json 格式、不刪任何檔；回執只新增檔案 |
| 已發生的回收 | MS_INVALIDATE 只丟乾淨快取，內容不變；下次讀取時重讀，無需復原 |
