# Nano Metal MXFP4 R1：記憶體源碼級獨立審查（2026-12-25）

分支：`research/nano-mxfp4-memory-r1-20261225`，起點 `232fbce47`（MXFP4 候選）。IQ3 對照 `84ee8fdb`（與遠端正式候選 `d183c6d` 的 `nc_engine.mm` 位元組相同，已用 `cmp` 確認）。
只新增文件與一支純算術帳本腳本；**未改 main、未碰現役 8080、未在 Mac 上執行任何東西**。沿用 `research/nano-metal-memory-r0-20261224 @b8e53dd`（帳本模型、P1/P4）與 `research/mac-filebacked-reclaim-r4 @7b9fc69`（逐檔 `msync(MS_INVALIDATE)`）。

標記：**SOURCE** 源碼可證；**MEASURED** 你的實機讀數；**DERIVED** 兩者的算術；**BOUND** 在寫明假設下成立的區間；**HYPOTHESIS** 未量證的推測；**NOT_VERIFIED** 待實機驗收。

## 1. 結論

1. **8080 本身沒有因 MXFP4 多出重複配置。**（SOURCE＋MEASURED）`alloc_scratch`、`make_execution_slot`、`NC_SLOT_*` 巨集、trunk 複製、DMTP、Vision 兩版相同（只有 `SMGRP` 64×24→80×24，約 0.5 KiB）。MXFP4 只新增第二分片的 `MAP_SHARED/PROT_READ` 映射。8080 可歸因增量＝模型 **+11.90 GiB**（READY +11.83）＋footprint **+0.17 GiB**。
2. **Free 下降 35.86 GiB 的帳可以完全閉合**（DERIVED，殘差 −0.06 GiB）：
   - 模型檔頁 **+11.90**（必然、合理）
   - **不屬於 8080 映射的檔案快取 +16.94**（就是「約 17 GiB 未歸因」）
   - 其他程序匿名頁 **+6.11**（ESTIMATE：系統 Anonymous − 8080 footprint）
   - wired **+0.80**、8080 footprint **+0.17**
3. **那 16.94 GiB 不是 8080 持有。**（BOUND）就算把兩個分片與 DMTP 整份都算成 8080 常駐（50.72 GiB 上界），File-backed 裡仍有 ≥25.85 GiB 屬於別的檔案；IQ3 時同一口徑只有 ≥8.91。之後 Free 自回升 6.45、File-backed 同步降 6.51，符合「乾淨的非映射快取被核心回收」。最可能的來源是切換後不再映射的舊 IQ3 GGUF（37.82 GiB）頁面，以及取得 MXFP4 分片時的複製來源頁；**這兩項是 HYPOTHESIS，要用 E0 逐檔普查證實**，報告不把它當證據。
4. **現行 Reclaim 看不到也放不掉這批快取，是源碼／設定層面的原因。**（SOURCE）`mac_filebacked_reclaim.py` 的普查只看「有程序映射的檔」＋`scan_dirs`（預設只有 `~/Movies`）＋`model_dirs`（預設空）＋Spotlight／learned 清單；若 `protect.json` 把整個 Strata 模型資料夾列為 `protected_path_prefixes`，舊 IQ3 檔會被分到 P 類，永遠不會成為候選。Downloads 等隱私資料夾則根本不開。
5. **8080 內確實存在、可無損消除的重複只有 trunk 一處，約 2.67–5.09 GiB。**（SOURCE）`NC_REPACK=0` 時 `sec1`（5.07 GiB）是非專家張量的逐位元組複本；同一批位元組中 2.665 GiB 又被 4 個 no-copy chunk 涵蓋並 requestResidency，另 2.426 GiB 在 chunk 外、讀完就不再用但沒有釋放。IQ3 版也一樣。
6. **只清外部快取，H3（strict free ≥36.22 GiB）仍做不到。**（ESTIMATE）外部快取與匿名回到 IQ3 水準時 Free 約 23.88 GiB，差 12.34 GiB；必須再加 8080 內的無損節省：trunk 去重（S1+S2）＋共用 prefill 工作區（P1，P=1）＋DMTP 歷史縮短（P4），推估 36.32–38.75 GiB，餘裕只有 +0.10～+2.53 GiB。P1 改 P=2 則不夠。
7. **READY 准入目前只剩 4.09 GiB 餘裕**（SOURCE：limit 91,268,055,040 − reserve 10,737,418,240 − actual 76,143,673,344）。精確 expert chunk（S1）可直接還 2.665 GiB。

## 2. 優先修改清單（細節見 03、04）

| 順位 | 項目 | 預估實體節省 | 精度 | 速度 | 風險 | 改動 |
|---|---|---:|---|---|---|---|
| 0 | **E0 唯讀普查**（不改任何東西） | 0 | — | — | 無 | 跑既有 `fbr_census` + 程序 footprint |
| 1 | **R1 Reclaim 設定**：讓不再映射的舊模型檔成為 C 類 | 外部 ≤16.94（依 E0） | 無 | 無 | 低 | 只改 `protect.json` |
| 2 | **S0 常駐量測**：READY 時用 `mincore` 量分片常駐，填 receipt 的 `weightPhysicalResidentBytes` | 0 | 無 | 無 | 極低 | +~40 行 |
| 3 | **S1 精確 expert chunks** | 2.665（READY 同步 −2.665） | 位元相同 | 預期不變 | 低 | ~40 行 |
| 4 | **S2 釋放 trunk 來源檔頁**（S1 之後） | 2.426＋S1 讓出的 2.665 | 位元相同 | 不變 | 低–中 | ~40 行 |
| 5 | **P1 共用 prefill 工作區**（沿用 r0） | 9.068（P=1）／6.045（P=2） | 位元相同 | decode 不變；多槽同時 prefill 會排隊 | 中 | 約 70 個 handle |
| 6 | **P4 DMTP 回滾歷史 8→2** | 0.708 | 位元相同 | 不變 | 低 | 小 |
| 7 | **S3 離線 metallib**（只有 E0 證實 MTLCompilerService 佔大量匿名才做） | 0～6.11（依 E0） | 需逐 kernel 比對 | load 變快 | 中 | 建置流程 |
| — | P3 Trunk zero-copy | 與 S1+S2 相同 | 同 | 同 | 中 | 61＋處 `setBuffer:sec1` | 
| 最後 | Indexer K Q4_0 | 1.4375 | **有損**（改 top-2048 選擇） | 未知 | 中高 | 不建議 |

P3 被 S1+S2 取代：兩者最後都是「專家 44.625＋trunk 一份」，但 S1+S2 不用動 61 處 kernel 綁定。

## 3. 文件

| 檔案 | 內容 |
|---|---|
| `01_SOURCE_AUDIT.zh-TW.md` | 逐段核對：分片 mmap、sec1、sec4_chunks、NoCopy、Residency Set、alloc_scratch、make_execution_slot、DMTP、Vision、runtime MSL，含行號 |
| `02_PHYSICAL_LEDGER.zh-TW.md` | 無重複計帳的物理帳本、17 GiB 拆解、預估與實測的界線 |
| `03_OPTIONS_RANKED.zh-TW.md` | 各措施的節省、精度、速度、風險排序 |
| `04_FIX_PLAN.zh-TW.md` | 每項的具體程式位置與修改草案（未編譯、未套用） |
| `05_AB_ACCEPTANCE.zh-TW.md` | 單變數 A/B 驗收、量測口徑、停止線 |
| `06_UI_RECONCILE.zh-TW.md` | 帳本與介面四種 free 的對帳、Wired 分類轉換的更正（12-25 補） |
| `mxfp4_mem_ledger.py` | 帳本算術；`--check` 自我檢查 PASS |

## 4. 需要你決定

| 編號 | 決策 |
|---|---|
| U-MX1 | 何時跑 E0（唯讀普查，不改記憶體狀態；`fbr_census` 會對檔案做 `mmap`＋`mincore`，不讀資料） |
| U-MX2 | E0 確認舊 IQ3 檔是主要來源後，是否改 `protect.json`（R1），讓 Reclaim 只對它做逐檔失效；IQ3 檔本身保留可回滾 |
| U-MX3 | 是否開 S0＋S1＋S2 的實作分支（不動 main，A/B 通過再談合入） |
| U-MX4 | P1 會讓「多槽同時 prefill」排隊；可接受的 4 槽同時 prefill TTFT 上限是多少 |
| U-MX5 | H3 共存的目標是否維持 36.22 GiB（決定 P1 要 P=1 還是 P=2） |
