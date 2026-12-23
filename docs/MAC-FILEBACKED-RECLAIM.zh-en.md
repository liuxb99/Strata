# Strata Monitor：Mac 檔案快取回收 / File-cache reclaim (R4)

## 當前發布狀態 / Current release status

- **唯讀監控，回收停用。** 現有 HTTP 預覽及回收入口在未完成可信本機 Director 授權整合前一律拒絕；UI 清楚顯示原因。唯讀 Preview memory 可讀取既有原生聚合帳本，顯示所觀測的空閒與缺口，不觸發檔案掃描或回收；未執行時顯示實際已回收 0 GiB。下方 R4 操作流程是先前研究候選的描述，不代表已開放。
- 回執以原始頁面計數計算精確 strict free 前後差值；映射駐留變化與全機可用容量差分分開，不將兩者歸因為實際已回收量。缺失或不一致的原始計數標記 NOT_VERIFIED。
- 獨立 macOS 隔離驗收：原生 C 語法檢查 PASS，回收模擬及唯讀回執測試 10/10、隔離 HTTP 拒絕測試 1/1、原有記憶體帳本 5/5、UI 6/6。原生單一自建 8 MiB 測試檔唯讀預覽 PASS；未執行實際回收。真實 Director 授權、GPU 回收與 H3 共存仍 NOT_VERIFIED。

**Read-only Monitor release; reclaim remains disabled.** No HTTP request authorizes inspection or reclamation until the trusted native Director path is integrated and verified. The prior R4 procedure below describes a research candidate, not an enabled capability. The local read-only UI preview displays the existing aggregate snapshot and explicitly reports 0 GiB when no reclaim operation was performed; it never calls an action endpoint. Raw memory counter deltas are observed, not attributed reclamation. Real Director authorization and production reclaim remain NOT_VERIFIED.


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
