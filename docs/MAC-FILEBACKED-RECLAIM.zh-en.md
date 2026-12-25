# Strata Monitor：Mac 檔案快取回收 / File-cache reclaim (R4, R5)

## 當前發布狀態 / Current release status

- **2026-12-23 起正式 Reclaim 不再依賴 Director 授權或租約（使用者決定）。** Monitor 的「Reclaim」按鈕直接可按，不必先 Preview；後端 `POST /mac-memory/reclaim/run` 一次完成：先釋放已知、確認閒置的 AI 程式，再丟棄沒有程序使用的乾淨檔案快取。沒有安全目標時回 200，釋放量 0 GiB。
- **身分驗證：** 只收 Strata 自己頁面送出的 JSON；設定了 API key 時必須帶 key；沒有 key 的伺服器只接受本機或 Tailscale 位址（100.64.0.0/10、fd7a:115c:a1e0::/48）的請求，其他一律 401。
- **只認得固定清單的 AI 程式**（`serve/server_parts/idle_ai_reclaim.py` 的 `PROFILES`）：舊版 H3 server（7836）、Draw Things gRPC server（7859）、Ollama、ComfyUI、llama.cpp server、MLX LM server。清單外的程序一律不動。
- **閒置要五項同時成立**（相隔 5 秒的兩次唯讀快照 `serve/fbr/fbr_procs.c`）：I1 不是受保護程式、也不是受保護程式的子孫（Strata、8080、ChatGPT、Hermes Gateway、Parsec、Tailscale、RDC/DirectWork、Director、Muse）；I2 沒有用戶端連線，有狀態 API 的程式（Ollama `/api/ps`、ComfyUI `/queue`、llama.cpp `/slots`）回報沒有執行中或排隊工作；I3 程式及子程序 CPU ≤ 單核 2%；I4 要結束的程式沒有開著寫入中的檔案（log 除外）；I5 pid、啟動時間、路徑從檢查到釋放都沒變。任一項無法確認就跳過並寫明原因。
- **釋放方式固定：** Ollama、ComfyUI 用它們自己的卸載 API（程序保留）；其他用 SIGTERM 並最多等 20 秒；launchd 管理的工作一律不動（KeepAlive 會被 launchd 重啟，`launchctl bootout` 在逾時後可能由 launchd 強制結束）。**不使用 SIGKILL**，沒有結束的程式回報 `*_STILL_RUNNING` 後保持原狀；有視窗的 App 內程序不結束。不執行任何由請求帶入的命令。
- **量測：** 每個程式以其程序樹的 phys_footprint 前後差計（與 ai-movies-go `3706a13` 驗證自有匿名記憶體釋放的量法相同）；檔案快取以 msync(MS_INVALIDATE) 逐檔丟棄（`3706a13` 與 E1 驗證過的機制）；另報全機 strict free 前後與差值（不歸因）、耗時、swapouts 差。每次寫 JSONL 回執。
- 仍為 NOT_VERIFIED：GPU 正在執行的判定只靠 CPU 與連線推斷；H3 共存。

**Formal Reclaim no longer depends on Director authorization or leases (user decision, 2026-12-23).** The Reclaim button calls `POST /mac-memory/reclaim/run`, which releases known AI programs confirmed idle (fixed profiles, five checks on two read-only snapshots, protected programs and their descendants never touched, fixed release methods, SIGTERM only, never SIGKILL, launchd jobs left alone) and then drops clean unused file cache. Nothing safe to release returns 200 with 0 GiB. Callers must come from Strata's own page and carry the API key, or, on a keyless server, come from this Mac or its tailnet.


## R5（2026-12-23）：找得到 H3 留下的快取、准入不只看 strict free / Finding H3's leftover cache; admission beyond strict free

**實機發現（Mac Studio 128 GB，唯讀探測）：**

1. **H3 退出後的快取不在掃描範圍。** 一次 H3 執行讀完 25.28 GiB 的 text encoder 權重後退出，22.18 GiB 仍在檔案快取，未映射、無程序使用、非 dirty；但權重放在家目錄下的 AI 模型資料夾，不在 `scan_dirs`（只有 `~/Movies`），所以 Reclaim 放 0 GiB。
2. **這些頁幾乎都是 speculative（預讀）。** speculative 0.23 → 22.41 GiB，free 40.3 → 17.2 GiB，兩者相加只少約 0.7 GiB。vm_stat 的 free 不含 speculative，所以 strict free 看起來少了 23 GiB；那次 H3 自己的記憶體閘門（只看 strict free）在 text encoder 之後從 40.2 掉到 15.1 GiB 而中止（exit 1）。
3. **`vm.vm_page_filecache_min` = 2932746 頁 = 44.75 GiB。** 檔案快取低於這條線時，macOS 改壓縮（再 swap）匿名記憶體，不再丟檔案快取。所以「file-backed 多」不等於「可用多」：系統自己會丟的只有線以上、沒在使用的乾淨快取；Reclaim 主動丟的則在線以下也有效。
4. **Strata 的 Wired 約 42 GiB 來自 GPU keep-alive**（`engine/metal/src/mtl_rt.mm`：最後一個 command buffer 後 120 s 內每 250 ms 名列所有 buffer；pressure 高於 normal 時暫停）。實測在最後一次推理後 121–139 s 自行降到 4.2 GiB。降下來的頁仍在記憶體裡（K/V 是匿名頁、模型是檔案頁），只是可以被壓縮，不是變成 free。
5. **Strata 引擎沒有可修剪的閒置 Metal buffer 池。** 每次配置就是一個 MTLBuffer，配置時清零（整塊常駐），釋放就交還；4 個 slot 的 K/V 共 12.70 GB 是服務容量本身。對常駐 Strata 而言，安全的外部釋放手段不存在：`/unload` 會停掉模型，`/v1/vram` 只縮 expert cache 且需 `--vram-elastic`。因此 Reclaim 不動 Strata，准入把它的 wired 當成「暫時、不可用」。

**修改：**

- **找檔案**（`fbr_census.c`、`mac_filebacked_reclaim.py`）：census 除了程序映射的檔案與 `scan_dirs`，另看 (a) 以前任何程式用過、或曾被發現乾淨未用的大檔（`learned.json`，只存路徑，留在本機）、(b) Spotlight 的 ≥256 MiB 檔案（`mdfind`，不開檔）、(c) `model_dirs`、(d) 可選的 `discover_roots` 限時走訪（預設空，見下方修正；`~/Library/`、`~/.Trash/`、`node_modules`、`.git` 等不進入；隱私資料夾與所有 `~/Library/Containers/` 一律不開）。`/Volumes/` 下的路徑不從清單取用（外接磁碟可能跳出權限詢問）。
- **准入**（新模組 `mac_memory_admission.py`，新唯讀路由 `POST /mac-memory/admission`）：可用量依序為 free + speculative + purgeable、線以上未使用的乾淨快取、Reclaim 可丟的乾淨未用檔、正常壓縮的有限額度（預設 6 GiB，只在 pressure normal 且壓縮器 < 12% RAM 時）。判定：READY_NOW、READY_KERNEL_DROPS_CACHE、READY_AFTER_RECLAIM、READY_WITH_COMPRESSION、NOT_ENOUGH、BLOCKED_PRESSURE、NOT_MEASURED。需求預設仍是 36.22 GiB（Director `nativeVideoMinFreePages`），可在 `protect.json` 的 `"admission": {"needBytes": ...}` 改。
- **正式 Reclaim 的目標**：預設 `goal: "h3"`，只丟到 strict free 達到需求加 2 GiB（Director 預檢與 H3 閘門讀的是 strict free；丟乾淨未用、含預讀的快取不損失什麼），不再一次丟光所有乾淨快取；`goal: "all"` 保留舊行為。回應附 `admissionBefore`、`admissionAfter`。
- **量測工具**：`fbr/fbr_h3_measure.py`（生成前、中、後取樣：VM 計數、Strata 與工作的 footprint/wired、/health 延遲，可選每階段一次 8-token 推理探測、Reclaim 前後、准入）、`fbr/fbr_alloc_probe.m`（以 Metal shared buffer 逐 GiB 配置到目標並寫滿，遇 pressure、swapout 或低於保留量即停，報配置成功比例與每步延遲，之後全部釋放）。兩者都只由人或其代理在 Mac 上執行，伺服器不會自動執行。
- `fbr_procs` 另報每個程序的 wired bytes；VM 行另報 filecache_min、iogpu.wired_limit_mb 與各計數的頁數。

**R5 實機驗收後的修正（2026-12-23 晚）：** 部署 `5bedd05` 後 H3 連跑兩次都 exit 0，配置 24 GiB 三次都 100%（約 48 ms/GiB），推理探測 0.167 s（H3 執行中 0.067 s），swapouts +0、pressure 1。但 Reclaim 兩次都放 0：家目錄走訪（約 81 萬次 lstat）讓 macOS 在 `kern.maxvnodes`（263168）上限回收 vnode，被回收的 vnode 連同檔案快取一起丟掉（2 GiB 控制檔 100% → 0%），所以「唯讀」預覽在量測之前就把 H3 殘留快取清掉了，不受預算、保護清單與回執約束。修正：`discover_roots` 預設改為空（只用 learned.json、Spotlight、model_dirs、scan_dirs），走訪另設總條目上限 40000（`--max-walk-entries`），回應多報 `walkEntries`。逐檔回收對 H3 殘留快取的效果要用修正版重跑驗收 A 才算證明。

**驗收 A 重跑（2026-12-24 09:56，本機 protect.json 關掉家目錄走訪，沒有重啟）：** Reclaim 在 H3 前逐檔釋放 39.9 GiB（strict free 1.9 → 42.3，清檔 4.5 s，含掃描 19.6 s），H3 後釋放 24.8 GiB（13.5 → 38.4，2.8 s / 17.9 s），兩次都 `BUDGET_REACHED`；H3 exit 0、22.2 s、尖峰 6.87 GiB；配置 24 GiB 在 Reclaim 前 0%（探測保留 8 GiB 而停）、兩次 Reclaim 後 100%（約 51 ms/GiB）；推理探測 0.152–0.237 s，H3 執行中 1.113 s（單次）；swapouts +0、pressure 1。發現准入判定在 H3 剛結束時（strict free 16.1、預讀 24.5 GiB）顯示 READY_NOW，但 H3 自己的閘門只看 strict free。修正：`verdict` 預設依 strict free 閘門判定（READY_NOW 需 strict free 達標；Reclaim 的候選能補足缺口時為 READY_AFTER_RECLAIM；否則 NOT_ENOUGH_FOR_STRICT_GATE），較寬的記憶體模型改放 `memoryVerdict`；`protect.json` 的 `"admission": {"strictFreeGate": false}` 可關。

**修正版 `3066cd0` 實機驗收（2026-12-24 12:28 部署，一次重啟）：** 預覽 9.0–9.7 s、walkEntries 2、2 GiB 控制檔掃描後仍 100% 在快取；H3 後 Reclaim 逐檔釋放 25.69 GiB（6 個檔、清檔 3.5 s、含掃描 17.6 s），strict free 13.06 → 38.75 GiB；H3 exit 0、20.2 s；配置 24 GiB 三次 100%（47–48 ms/GiB）；推理探測 0.062–0.157 s；swapouts +0、pressure 1。發現 Reclaim 丟了 8080 視覺模型檔 0.84 GiB 的快取（已載入引擎記憶體、檔案已關，所以被當成未使用）。修正：與 Strata 使用中的檔案同一資料夾的檔案、以及 Strata 執行時所有 `.gguf` 一律保護（`protect_gguf_while_strata_runs`，預設開）。

**仍需在別處處理（不在本 repo）：** H3 自己的中途閘門只看 strict free，會被它自己讀權重產生的 speculative 頁擋下；它的 text encoder 讀取路徑也把 22 GiB 留在快取。這兩點要在 mmh3 修（把 speculative 計入、或讀完後丟掉自己的快取）。Strata 的 keep-alive 若要在 H3 開跑前提早結束，需要改引擎並重建（與現役引擎版本不同），本輪未做。

**R5 summary.** On-device: an exited H3 run left 22.18 GiB of its text encoder in the file cache, almost all speculative (read-ahead) pages, in an AI model folder the census never looked at, so Reclaim freed 0 GiB; H3's own strict-free guard then aborted mid-run. The file-cache floor is 44.75 GiB; Strata's 42 GiB wired is its 120 s GPU keep-alive and drops by itself; Strata's engine has no idle Metal pool to trim. Changes: the census also looks at learned files, Spotlight's large files, model_dirs and a time-limited home walk (Library, containers and privacy folders never entered); a read-only admission model and route that counts free + speculative + purgeable, clean unused cache above the floor, Reclaim's pool and a bounded compression allowance; the formal Reclaim drops only what H3 still needs (goal "h3") unless asked for all; a measurement harness and a Metal allocation probe for before/during/after acceptance.

## 做什麼 / What it does

Monitor 的「Physical memory ledger」卡片新增「File cache reclaim」：

1. **Preview reclaim**（唯讀）：列出每個被程序映射的檔案，以及設定資料夾裡的檔案的快取量，分成受保護、使用中、乾淨未使用等類別，計算距離 H3 門檻 36.22 GiB 的缺口。不改變任何東西。
2. **Reclaim N GiB**：先跳出確認對話框；只丟「乾淨、沒有任何程序映射或開啟、不在受保護或 H3 資料夾」的檔案快取，一次一個檔案（`msync(MS_INVALIDATE)`），丟到 N GiB 為止。Strata 的模型檔被 Strata 映射，永遠不是候選。每次回收都寫收據。

不需要 root；不呼叫 purge、不送訊號給任何程序、不改 sysctl、不改門檻、不改 vm_stat 讀法。遇到 pressure 不是 normal 或出現新 swapout 立即停止。

Adds "File cache reclaim" to the Monitor's physical memory ledger: a read-only preview and a confirmed reclaim that drops only clean, unused file cache, one file at a time, with a receipt. Strata's model files are mapped by Strata and never candidates. No root, purge, signals or sysctl writes.

## 檔案 / Files

| 檔案 | 變更 |
|---|---|
| `terminal/serve/server.py` | 新增兩個 POST 路由 `/mac-memory/reclaim/plan`、`/mac-memory/reclaim`（需 API key 授權、只接受 Strata 自己頁面送出的 JSON） |
| `terminal/serve/server_parts/mac_filebacked_reclaim.py` | 規劃與執行；第一次使用時以 `/usr/bin/clang` 編譯工具並依原始碼雜湊快取 |
| `terminal/serve/fbr/` | `fbr_census.c`、`fbr_evict.c`、`fbr_common.h`、`fbr_plan.py`（與研究分支 R4 相同） |
| `terminal/serve/web/index.html`、`app.js` | 預覽與回收按鈕、結果顯示 |
| 測試 | `terminal/serve/test_mac_filebacked_reclaim.py`（7）、`app/host/tests/terminal-memory-ledger.test.mjs`（新增 2） |

## 設定 / Configuration

資料夾：`~/Library/Application Support/Strata/fbr/`（或環境變數 `STRATA_FBR_HOME`）。可選的 `protect.json`：

```json
{
  "protected_process_names": ["Hermes Gateway"],
  "protected_path_prefixes": ["~/AI/strata-models/"],
  "h3_warm_path_prefixes": ["~/AI/h3-speed-project-20261210/agent-b/mmh3-src/models/", "~/AI/h3-metal/MiniMax-H3/"],
  "never_evict_path_prefixes": [],
  "scan_dirs": ["~/Movies", "~/models"]
}
```

預設受保護程序名（只能增加、不能移除）：strata、chatgpt、hermes、parsec、tailscale、director、rdc、muse、mmh3、h3。收據在 `receipts/`，最近一次 census 與 plan 在 `last/`（含完整路徑，只留本機）。

隱私權保護的位置（~/Desktop、~/Documents、~/Downloads、~/Music、~/Pictures、Mail、Messages、Safari、`Library/Containers/com.apple.*`、Group Containers 等）一律不開啟、不量測、不回收，即使寫在 scan_dirs 也會跳過；每個檔案與每個資料夾的 open() 另有 1.5 s 時限（不用 fts，避免它自行開啟子資料夾而卡住）；`~/Movies/TV`（Apple TV 資料庫）也排除。「~」與隱私判斷一律用帳號的真正家目錄（password database），不用 `$HOME`，因為現役服務的 HOME 指向 Strata 的 candidate/home。設定資料夾預設也在真正家目錄下。原因：2026-12-23 第一次部署時，census 卡在 ~/Music 資料庫檔的 open()（部署紀錄見 `deploy/mac-filebacked-reclaim-20261223`）。

## 部署與回滾 / Deploy and rollback

- 只換靜態檔（index.html、app.js）不需重啟；但 `server.py` 與新模組需要重啟 8080 前端服務，會中斷進行中的請求。**部署時段要經使用者同意。**
- 回滾：還原上述檔案即可；新模組不被呼叫時不做任何事。已丟掉的只是乾淨快取，不需資料回滾。

## 驗證狀態 / Verification

- PASS：Linux 上 Python 7/7（含實際 HTTP 路由：415、403、400、404、200）、既有 `test_mac_memory_ledger` 5/5、`test_security` 32/32、Node UI 測試 6/6；C 工具以 zig cc 交叉編譯 macOS arm64 無警告。
- E0（2026-12-23 Mac Studio，Darwin 27.2.0）實測：census 唯讀 4.9 s，Strata 模型 18.55 GiB 正確歸為受保護。
- NOT_VERIFIED：Mac 上的實際回收效果（E1 控制檔驗證進行中）、部署後的瀏覽器操作。

## R2：真釋放還是換桶 / Real release or bucket change (2026-12-25)

macOS 的「File-backed」只算還在可分頁佇列上的檔案頁（xnu `host.c`：`external_page_count = vm_page_pageable_external_count`）。GPU 工作時 Metal 把 Strata 的 no-copy 模型頁與 GPU 緩衝釘住，它們改記在 Wired；閒置後再回來。所以 File-backed 與 Wired 可以各擺動數十 GiB 而沒有任何頁被釋放（Mac Studio 實測：File-backed 61.15→15.58、Wired 4.76→69.49、Free 17.55→17.06）。R2 只用 **已佔用 O = total − strict free − speculative** 判斷，回執多了：

- `ledger` 行：T0（執行前）、T2（剛結束）各桶位元組與 O；`verdict` 行（`serve/server_parts/reclaim_verdict.py`）。
- `POST /mac-memory/reclaim/finalize {"receipt": "<run receipt>", "phase": "T3_60" | "T3_300"}`：時間到了由呼叫端來問（不常駐輪詢），再取一次 VM，並用 census 看被失效的檔有沒有被讀回。
- 裁決：`CLASSIFICATION_SHIFT`（換桶，不是釋放）、`NO_SAFE_TARGET`（0 GiB，正常）、`OVER_BUDGET`、`REFILLED`、`PAID_BY_COMPRESSION`、`NOT_VERIFIED`、`REAL_RELEASE_SINGLE`（單次，待對照）。
- `goal: "control"`：同樣的 census、plan 與量測，什麼都不放；`serve/fbr/fbr_ab.py --pair CONTROL TREATMENT --pair …` 用至少兩對、每對都 > 0 才判 `REAL_RELEASE`。
- 本版同時帶入逐窗口預算（12-24 請求 8 GiB 卻掉 37.81 GiB 的修正）、保護 Strata 自己的模型檔、admission 依 strict free 閘門；同一秒的兩次回收不再共用或覆蓋回執，逐檔證據有自己的回執（lease 後綴 `-files`）。

設計全文：`research/filebacked-census-reclaim-r2-20261225` 分支 `docs/research/filebacked-census-reclaim-r2/`。Mac 上的效果 NOT_VERIFIED，驗收步驟見 R2 設計 08 的 A6–A11。
