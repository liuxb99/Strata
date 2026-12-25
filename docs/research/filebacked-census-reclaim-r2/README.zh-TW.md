# Strata File-backed Census & Reclaim R2：設計研究（2026-12-25）

分支 `research/filebacked-census-reclaim-r2-20261225`，起點 main `3066cd0`。只新增文件與一支純算術參考帳本（含 16 個測試）；**未改 main、未碰 8080、未在 Mac 上執行任何東西、未下載權重、未刪任何檔**。Claude 負責設計與獨立審查；Mac 實測由小豆執行。

沿用並核對：main 的 `fbr_census`／`fbr_plan`／`fbr_evict`／`fbr_procs`／`fbr_alloc_probe`／`fbr_h3_measure`、`mac_filebacked_reclaim.py`、`mac_memory_admission.py`；Nano 線的 Monitor（`mac_memory_ledger.py`、`nano_weight_receipt.py`、`/metrics?memory_ledger=1`）與引擎 `nc_engine.mm`（S1/S2 `95f497a`、P1 static `c49a82f`、R1 `90b6908`）；未合入的 `d8d1dd1`（逐窗口預算）與 `c083dd9`（保護 Strata 模型檔）；XNU 原始碼（`apple-oss-distributions/xnu` main）。

標記：SOURCE／MEASURED／DERIVED／HYPOTHESIS／NOT_VERIFIED，定義見 01。

## 1. 結論

1. **維護恢復時 File-backed 61.15→15.58、Wired 4.76→69.49、Free 只差 −0.49，是分類轉換，沒有回收任何實體頁。**（SOURCE＋MEASURED）XNU `host.c:871` 的 File-backed 只算「可分頁」檔案頁；`vm_page_wire()` 把頁移出可分頁佇列（`vm_resident.c:5371`、`:9931`）。GPU 工作時 Metal 把 no-copy 模型頁與 KV／scratch 釘住，閒置後放開。所以任何以「File-backed 下降」為成功的判準都錯。R2 唯一判準是跨分類不變的「已佔用 O = total − free − speculative」在穩定後下降，且沒有被壓縮或 swap 吃掉（05）。
2. **清點要以擁有者為準，不以路徑猜。**（設計）引擎宣告自己擁有、已關檔仍依賴、可放的資源（owner manifest，03）；census 只負責量（mincore）與去重（dev/ino；打不開的檔用 `pri_obj_id` 取 region 下限）。這同時解掉 c083dd9 的 vision projector 誤判與「現役／閒置舊模型」分不清。
3. **未歸因 13.446 GiB 可以拆小，但拆不完。**（SOURCE）現行 census 對系統檔完全不量、隱私路徑與打不開的檔直接消失、匿名與 COW 副本不記。R2 讓它們各自成類並給覆蓋率；root 程序（E0：242 個）與「沒人映射也不在名單上」的快取仍是缺口，照實顯示。
4. **能真的還 RAM 的只有兩種動作：** ①對無人擁有、無人映射、乾淨的檔逐窗口 `msync(MS_INVALIDATE)`；②擁有者自己放掉它宣告閒置的資源（S2 模式、P1 退場 bank）。`munmap`、`MADV_DONTNEED`、`MADV_FREE`（共享 vnode）、Residency Set `endResidency` 都只換位置或什麼都不做（04，附源碼行號）。`F_NOCACHE` 是預防，不是回收。
5. **回執要有穩定後與對照組。**（設計）T0／T2／T3（60 s、300 s）、逐窗口 mincore、T3 讀回檢查、推理探針；正式單次執行最多判 `REAL_RELEASE_SINGLE`，只有 `C T C T` 兩對效果都 > 0 才判 `REAL_RELEASE`；可用容量以 `fbr_alloc_probe` 實配證明（05、08 A7–A8）。
6. **兩個已驗修正還不在 main**：逐窗口預算（12-24 請求 8 GiB 實掉 37.81）與保護 Strata 模型檔（誤掉 0.84 GiB）。R2 實作第一步就是把它們帶進來（08 R2-0）。

## 2. 優先序（細節與程式位置見 08）

| 順位 | 項目 | 改動 |
|---|---|---|
| R2-0 | 帶入 `d8d1dd1`＋`c083dd9` | cherry-pick |
| R2-1 | 跨分類不變的回執裁決 | `mac_filebacked_reclaim.py` ~120 行，不改回收行為 |
| R2-2 | Census v2 欄位（系統檔照量、REGION_ONLY、COW、匿名彙總、樣本狀態、覆蓋率） | `fbr_common.h`、`fbr_census.c` ~150 行 |
| R2-3 | 分類 R2 與不重複帳本 | `fbr_plan.py`、`mac_memory_admission.py` ~100 行 |
| R2-4 | Owner manifest（`NC_MEM_MANIFEST=1`，預設關） | `nc_engine.mm` ~80 行＋server ~80 行 |
| R2-5 | Monitor `memoryCensus` 與表格 | `server.py`、`app.js` ~160 行 |
| R2-6 | OWNER_RELEASE（P1 bank、vision staging） | 依 E-W3 與 P1 動態版 |
| R2-7 | 模型取得／校驗用 `F_NOCACHE` | 小 |

## 3. NOT_VERIFIED

- 所有 R2 程式碼：本輪**只有設計與參考帳本**，沒有改產品程式、沒有編譯 C／ObjC、沒有在 Mac 上跑。
- GPU 閒置多久後模型頁回到 File-backed（E-W1）；`ri_wired_size` 是否含 IOGPU 釘住的頁（E-W2）；`setPurgeableState:Empty` 是否立即增加 free（E-W3）；census 本身是否完全唯讀（E-W5）。
- 現役 Monitor／Reclaim 跑的是哪個 commit、`protect.json` 內容（看不到 Mac）。
- 未歸因能拆到多少：要等 census v2 實跑。
- P1 持續實體釋放、H3 共存（沿用 P1 static 的 NOT_VERIFIED，R2 只提供收據）。
- XNU 引用以 2026-12-25 的 main 為準；Mac 上的 macOS 版本行為可能不同（以 A1–A12 實測為準）。

## 4. 給小豆的實測清單（依序；前四項唯讀）

| # | 內容 | 改變記憶體？ |
|---|---|---|
| M0 | 回報現役 8080 引擎與 server／Monitor 的 commit、`protect.json`（去敏）、`fbr` home 裡 learned.json 筆數 | 否 |
| M1 | A3＋A4：8080 一次短請求後 1 Hz × 120 s 記 vm_stat、兩分片 mincore（`NC_MXFP4_RESIDENCY_AUDIT` 已有）、`fbr_procs` 的 8080 `wired_bytes` | 否 |
| M2 | A1：2 GiB 對照檔＋census 連跑兩次 | 否（驗證它真的否） |
| M3 | A6：下一次例行維護恢復時 1 Hz 記帳本（不為此重啟） | 否 |
| M4 | R2-1～R2-3 實作後：A5 census v2 唯讀一次 | 否 |
| M5 | A7＋A8＋A9＋A10＋A11：測試自建 4 GiB／8 GiB fixture 的 `C T C T` | 是（只動 fixture） |
| M6 | A12：獨立小程式的 purgeable Empty | 是（只動自己的 4 GiB） |

M5、M6 需要你的維護授權；M0–M4 只讀。

## 5. 需要你決定

| 編號 | 決策 |
|---|---|
| U-CR2-1 | 是否開 R2 實作分支並先做 R2-0＋R2-1（不改回收行為，只改判定與回執） |
| U-CR2-2 | owner manifest 放在 Nano 線引擎（`NC_MEM_MANIFEST=1` 預設關）是否可以 |
| U-CR2-3 | 系統檔「量但永不回收」是否可以（多開數百個已被映射的系統檔做 mincore，不讀資料） |
| U-CR2-4 | 正式 Reclaim 在只有單次結果時，Monitor 顯示「待對照」而不顯示為成功，是否可以 |
| U-CR2-5 | 是否允許一次性 root 唯讀清點補 242 個看不到的程序（預設不做） |
| U-CR2-6 | M5／M6 的維護時段 |

## 6. 文件

| 檔案 | 內容 |
|---|---|
| `01_EVIDENCE_AND_SOURCE.zh-TW.md` | 現有工具逐段核對、XNU 源碼、分類轉換的解釋、過去事故與對策 |
| `02_CENSUS_DESIGN.zh-TW.md` | 身分與去重、資料來源、分類表、不重複帳本、覆蓋率、`strata.memcensus/2` |
| `03_OWNER_MANIFEST.zh-TW.md` | `strata.memowner/1`、寫入點、驗證規則 |
| `04_MECHANISMS.zh-TW.md` | mincore、region info、MS_INVALIDATE、munmap、madvise、F_NOCACHE、Residency Set、purgeable；決策表；E-W1..5 |
| `05_RECLAIM_AUTH_RECEIPT.zh-TW.md` | 授權、量測點、`strata.reclaim-receipt/2`、裁決、A/B 差中差 |
| `06_MONITOR.zh-TW.md` | API、`memoryCensus`、隱私與顯示規則 |
| `07_COEXIST_P1_H3.zh-TW.md` | S1/S2、四槽 256K、Vision、DMTP、Director、P1、H3 |
| `08_PLAN_ACCEPTANCE_ROLLBACK.zh-TW.md` | 優先序與程式位置、格式一覽、限制、驗收矩陣 A0–A13、回滾 |
| `reference/census_r2_ref.py`、`reference/test_census_r2_ref.py` | 參考帳本與裁決；`python3 -I reference/test_census_r2_ref.py` → 16/16 OK |
