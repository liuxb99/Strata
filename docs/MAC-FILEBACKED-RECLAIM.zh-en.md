# Strata Monitor：Mac 檔案快取回收 / File-cache reclaim (R4)

## 當前發布狀態 / Current release status

- **2026-12-23 起正式 Reclaim 不再依賴 Director 授權或租約（使用者決定）。** Monitor 的「Reclaim」按鈕直接可按，不必先 Preview；後端 `POST /mac-memory/reclaim/run` 一次完成：先釋放已知、確認閒置的 AI 程式，再丟棄沒有程序使用的乾淨檔案快取。沒有安全目標時回 200，釋放量 0 GiB。
- **身分驗證：** 只收 Strata 自己頁面送出的 JSON；設定了 API key 時必須帶 key；沒有 key 的伺服器只接受本機或 Tailscale 位址（100.64.0.0/10、fd7a:115c:a1e0::/48）的請求，其他一律 401。
- **只認得固定清單的 AI 程式**（`serve/server_parts/idle_ai_reclaim.py` 的 `PROFILES`）：舊版 H3 server（7836）、Draw Things gRPC server（7859）、Ollama、ComfyUI、llama.cpp server、MLX LM server。清單外的程序一律不動。
- **閒置要五項同時成立**（相隔 5 秒的兩次唯讀快照 `serve/fbr/fbr_procs.c`）：I1 不是受保護程式、也不是受保護程式的子孫（Strata、8080、ChatGPT、Hermes Gateway、Parsec、Tailscale、RDC/DirectWork、Director、Muse）；I2 沒有用戶端連線，有狀態 API 的程式（Ollama `/api/ps`、ComfyUI `/queue`、llama.cpp `/slots`）回報沒有執行中或排隊工作；I3 程式及子程序 CPU ≤ 單核 2%；I4 要結束的程式沒有開著寫入中的檔案（log 除外）；I5 pid、啟動時間、路徑從檢查到釋放都沒變。任一項無法確認就跳過並寫明原因。
- **釋放方式固定：** Ollama、ComfyUI 用它們自己的卸載 API（程序保留）；其他用 SIGTERM 並最多等 20 秒；launchd 管理的工作一律不動（KeepAlive 會被 launchd 重啟，`launchctl bootout` 在逾時後可能由 launchd 強制結束）。**不使用 SIGKILL**，沒有結束的程式回報 `*_STILL_RUNNING` 後保持原狀；有視窗的 App 內程序不結束。不執行任何由請求帶入的命令。
- **量測：** 每個程式以其程序樹的 phys_footprint 前後差計（與 ai-movies-go `3706a13` 驗證自有匿名記憶體釋放的量法相同）；檔案快取以 msync(MS_INVALIDATE) 逐檔丟棄（`3706a13` 與 E1 驗證過的機制）；另報全機 strict free 前後與差值（不歸因）、耗時、swapouts 差。每次寫 JSONL 回執。
- 仍為 NOT_VERIFIED：GPU 正在執行的判定只靠 CPU 與連線推斷；H3 共存。

**Formal Reclaim no longer depends on Director authorization or leases (user decision, 2026-12-23).** The Reclaim button calls `POST /mac-memory/reclaim/run`, which releases known AI programs confirmed idle (fixed profiles, five checks on two read-only snapshots, protected programs and their descendants never touched, fixed release methods, SIGTERM only, never SIGKILL, launchd jobs left alone) and then drops clean unused file cache. Nothing safe to release returns 200 with 0 GiB. Callers must come from Strata's own page and carry the API key, or, on a keyless server, come from this Mac or its tailnet.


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
