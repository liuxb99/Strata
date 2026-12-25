# Claude 獨立審查：小豆的測試檔專用防護（f670537）＋ Census v2 補齊（2026-12-25）

分支 `impl/filebacked-census-reclaim-r2-nano-census-20261225`，起點 `f670537`（小豆防護候選，其下為 `3cce2d0`）。main、8080 未動；Claude 沒有在 Mac 上執行任何東西。

## 1. 防護候選審查結論：ACCEPT（限驗收模式）

小豆指出的問題成立：`3cce2d0` 的 `budgetBytes` 只限總量、`releasePrograms=false` 只擋程式；測試檔缺失、沒讀滿、被占用或計畫順序不如預期時，同一個 4 GiB 預算會落到其他乾淨快取。事後看回執不能當事前授權。這是我原 M5 步驟的漏洞。

防護候選的做法我逐行看過，並在雲端重跑：

| 檢查 | 結果 |
|---|---|
| 開關只能由啟動環境 `STRATA_FBR_ACCEPTANCE_ONLY=1` 打開，HTTP 無法選檔 | 成立（`__init__` 讀一次） |
| 私有 manifest：本人擁有、0600 類權限、單一連結、≤4 KiB、欄位固定 | 成立 |
| 測試檔：`~/Movies/strata-r2-fixture-<nonce>/r2-fixture-4g.bin`、資料夾與檔都私有、4 GiB、dev/ino/size/mtime_ns 一致、不能是符號連結 | 成立 |
| census 不走資料夾、不 learn、不用 Spotlight，候選只留完全相符的一筆；0 或 ≥2 筆就沒有候選 | 成立 |
| `_evict_locked` 再確認 plan.tsv 只有一行、身分一致、預算 ≤ 4 GiB；`run_all` 只接受 control 或 `all`＋4 GiB＋不放程式 | 成立 |
| `fbr_evict.c`：其他程序唯讀開著也跳過／中止 | 成立；對正常模式也更嚴格，但與計畫的 O 類一致，不會多放 |
| 測試：雲端 Linux 60 項通過（另 1 項為既有 macOS 專屬路由測試，我用 darwin 模擬重跑也通過）；`fbr_evict`／`fbr_census`／`fbr_procs` 以 zig cc 交叉編譯 aarch64-macos、x86_64-macos，`-Wall -Wextra -Werror` 通過 | — |

注意事項（不阻擋，已處理或寫進步驟）：

- **F1 看不見的 root 程序。** Spotlight（mds）、Time Machine 以 root 執行，census 看不到它們是否開了測試檔。對安全無影響（MS_INVALIDATE 只丟乾淨頁，對方下次讀會重新載入），但會造成被讀回或背景雜訊。步驟改為在測試資料夾先放空檔 `.metadata_never_index`，並在回收後的 T3 用 refill 檢查。
- **F2 模式必須看得出來。** 已加：回收回執與 run 結果多 `acceptanceOnly`；Monitor 的 census 摘要也標 `acceptanceOnly`。驗收結束要移除環境變數並再重啟一次，否則正式 Reclaim 只能動測試檔（安全方向的失效）。
- **F3 寫入後的髒頁。** `dd` 寫完的頁是 modified，計畫會把它分到 D 類而不給候選（安全，但該臂白跑）。步驟加 `sync`，並在第一臂前用 plan 確認 `candidateBytes≈4 GiB`。
- **F4 名稱與權限。** 防護要求資料夾名帶 nonce、權限 0700、檔 0600；我原步驟的 `mkdir -p ~/Movies/strata-r2-fixture` 不符合，已改。

## 2. Census v2（本次補齊）

| 部分 | 做了什麼 | 位置 |
|---|---|---|
| 系統檔 | 被程序映射的系統檔「照量不收」：mmap＋mincore 量駐留、分到 X 類；每個 (dev,ino) 只收一次、上限 2,000 檔；swap、/dev 永不開 | `fbr/fbr_census.c` |
| 打不開的檔 | 隱私資料夾的檔永不開；被拒、逾時、移動的檔不再消失：用映射它的程序中最大的 region 駐留量當下限，`access: REGION_ONLY`，隱私檔不輸出路徑；新類 R，永不成為候選 | `fbr/fbr_census.c`、`fbr/fbr_plan.py` |
| COW 副本 | 每檔與總計 `cow_private_bytes`（`pri_pages_shared_now_private`） | `fbr/fbr_common.h`、`fbr_census.c` |
| 匿名彙總 | 可讀程序的匿名 region 駐留，同一 VM 物件（obj_id）只算一次，分 malloc／GPU・IOKit（IOKit、IOSurface、IOAccelerator）／其他；只輸出總數 | `fbr/fbr_common.h`、`fbr_census.c` |
| 未歸因區間 | `unattributed_low/high`：被量到的頁可能在 Wired，沒有閒置 GPU 樣本時只給區間；`sample_state: UNKNOWN` | `fbr_census.c` |
| 准入 | X、R 算「使用中」，不再被當成核心可自行丟掉的快取（更保守） | `server_parts/mac_memory_admission.py` |
| 每類摘要 | `memory_census.py`：11 類（現役模型、無人使用的模型、其他未用快取、其他程式映射、開著、寫入中、髒頁、受保護、H3、系統、打不開）各自 GiB、檔數、狀態、是否可回收；模型只給檔名與擁有者（Strata／其他程式），不給資料夾或 PID；覆蓋率與匿名彙總 | `server_parts/memory_census.py` |
| API | `POST /mac-memory/census`（唯讀清點，同一把鎖與呼叫者驗證）；`GET /metrics?memory_ledger=1` 多 `memoryCensus`（最近一次清點的快取，GET 不會觸發清點） | `server.py`、`mac_filebacked_reclaim.py` |
| UI | Monitor 新增「File cache by owner」表、模型清單、未歸因區間與覆蓋率、「Count file cache」按鈕；全部用 textContent | `web/index.html`、`web/app.js`、`web/app.css` |
| 測試 | Python 新增 4 項（`test_memory_census.py`），Node 新增 3 項（`app/host/tests/terminal-memory-census.test.mjs`）；既有 Node 測試 `terminal-memory-ledger` 8/9，失敗那項在 `f670537` 上原本就失敗（`mon-native-weight-receipt` 元素） | — |

沒做（仍 NOT_VERIFIED／未開始）：

- **Owner manifest（R2-4）**：引擎端宣告現役／已關檔仍依賴／閒置。現在「現役模型」＝Strata 映射的模型檔，或 Strata 執行時受保護的 `.gguf`。所以 Strata 執行時，沒人用的舊 `.gguf` 也會顯示成「現役模型」（受 c083dd9 保護），要等 manifest 才分得開。
- **靜止樣本**：沒有 GPU 閒置訊號，所有清點都標 `UNKNOWN`，未歸因只給區間。
- Mac 上實際清點的覆蓋率、耗時、vnode 影響（A1、A5）；正式部署、A6、C T C T、實體釋放量、延遲。

## 3. 下一步給小豆（取代原 DEPLOY_ACCEPT 的 M5）

見同目錄 `DEPLOY_ACCEPT.zh-TW.md` 已更新的 §4b 與 §5：先部署本分支並重啟（同時記 A6），跑一次唯讀清點，再以驗收模式跑 C T C T，最後移除驗收模式再重啟一次。
