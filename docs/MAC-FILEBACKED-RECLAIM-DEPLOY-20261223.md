# Mac 檔案快取回收 UI：Strata 8080 部署紀錄（2026-12-23）

**結果：驗收失敗，已還原。現役 8080 仍是 main `388b556` 的檔案，`/health` 200。**

來源 `7740ed2`。repo 的 `terminal/serve/X` 對應現役 `strata-control-0.1.77-macos-arm64/serve/X`。
啟動方式：launchd `org.ai-movies.strata.qwen4.8080`（KeepAlive=false，exit timeout 5 s）。
為避免 launchd 逾時送 SIGKILL，不用 `kickstart -k`：只送 SIGTERM，等全部退出後再 `launchctl kickstart`。

## 時間（CST）

| 時間 | 事件 |
|---|---|
| 13:16:10 | 前置檢查通過，8 個檔案複製並核對 SHA |
| 13:16:40 | 連續 30 秒閒置（無進行中、無排隊） |
| 13:16:41–13:16:48 | 第一次重啟：約 2 秒正常退出，`/health` 200、四槽 idle |
| 13:16:48–13:18:48 | `POST /mac-memory/reclaim/plan`：120 秒逾時，回 **500** |
| 13:18:48–13:18:55 | 自動還原 8 個路徑並第二次重啟，`/health` 200、四槽 idle |

## 驗收

| 項目 | 結果 |
|---|---|
| `/health` | 200 |
| 四槽 | 4 槽 idle，context 262144；engine 欄位與部署前無差異 |
| `/metrics?memory_ledger=1` | 有 memoryLedger |
| `POST /mac-memory/reclaim/plan` | **500，失敗** |
| swapouts／pressure | 132566219 → 132566219（+0，還原後讀取）／1 |
| 設定檔、引擎執行檔、LaunchAgent SHA | 不變 |
| 其他受保護程序 PID 與啟動時間 | 不變 |

沒有按 Reclaim，也沒有 POST `/mac-memory/reclaim`。

## 失敗原因

- `fbr_census` 停在單一個 `open()`（以 `sample` 量到）。檔案是 `~/Music` 資料庫內、由 Apple 的 AMPLibraryAgent 映射的 `MusicCatalogData.db-shm`。
- 從一般 shell 執行同一程式也會卡住，與 Strata 無關。加 `O_NONBLOCK` 無效。
- `--budget-s` 只在檔案之間檢查，擋不住卡住的 `open()`。
- 對照：測試版略過 `~/Music` 後約 4 秒完成（從 shell 執行，未在 launchd 環境驗證）。
- 推論（未證實）：macOS 隱私權保護在等待媒體資料庫的授權。

建議：census 不要開啟受隱私權保護的路徑，並對單一檔案的 `open()` 設時限；修正後先在部署前於 shell 驗證。

## 影響

服務重啟兩次。重啟前四槽保留的對話 KV（115806／22450／48798／28510 tokens）已清空，下次請求需重新讀入提示。

## 部署前 SHA-256（已還原為此狀態）

```
1c72417062ea9af4f6d50d08a16174eaec9cd7ada4e7905ffa226fa0c416f2f4 644 server.py
85ec11677ef1a94fcfb85615b9f3bbff64422affbe8f01812040d2e361bf9c5c 644 web/index.html
2d10b29320b446e85dd919cd23d6f8d014a8f3e86bb175d575e879f714b8857a 644 web/app.js
ABSENT - server_parts/mac_filebacked_reclaim.py
ABSENT - fbr/fbr_census.c
ABSENT - fbr/fbr_evict.c
ABSENT - fbr/fbr_common.h
ABSENT - fbr/fbr_plan.py
```

## 曾部署的 7740ed2 SHA-256

```
80a104064059e8abe1029f51b8af5a98574bf48b94485b42d04264208810bcb0 server.py
30580833d71275e44908aa2e29b31b461990c643124e4c81fb101271c6ddfa80 web/index.html
c6f5fbed3d81022ce326b78dc7bea4380dcc675164c6ad49f87b719cb410d5c0 web/app.js
6a7429d2b29ac5375883ee96b5e89694d50170a85c11640dfce01546fa269192 server_parts/mac_filebacked_reclaim.py
8944fa81ba0c5999a4913036b75fb004220a6a065bd57db04074eb71e91e7a3b fbr/fbr_census.c
fede38184b976848a9d0f1efaac6ae75b32415522738aa7d3c95e5acc2b1a1c6 fbr/fbr_evict.c
1c1792705daa6aafc85d9d32f83f54e9907ea4d4c1df643d15b0f78be5fa4dcb fbr/fbr_common.h
97faed8dabfd69c37c9e297d5fccd02af291221bc884dbd05f62ce81d2816a46 fbr/fbr_plan.py
```

---

# 第二次嘗試：main `76113c2`（2026-12-23）

**結果：部署前的 shell 實測未通過，因此沒有換檔，也沒有重啟。現役 8080 仍是 `388b556` 的檔案，`/health` 200。**

單元測試（現役 strata-control python）：12 項通過。

`MacFileBackedReclaim(home=<暫存>).plan()`，只預覽：

| 環境 | 回應 | 耗時 | candidateBytes | openTimeouts |
|---|---|---|---|---|
| 一般 shell（`HOME` 為真正家目錄，會掃描 `~/Movies`） | **500，逾時** | 90.1 s | 無 | 無 |
| 模擬 LaunchAgent 環境變數（`HOME=.../candidate/home`，該處沒有 Movies） | 200 | 4.2 s | 0 | 1 |

swapouts 前後皆為 132566219。

## 原因與待修

1. `sample` 顯示卡在 `fts_read → fts_build → open$NOCANCEL`：`--scan` 走訪時由 fts 自行開啟子資料夾，沒有經過 `fbr_open_timed`。不加 `--scan` 即正常完成。
2. `fbr_path_private()` 以環境變數 `HOME` 判斷，但現役服務的 `HOME` 是 `candidate/home`，所以真正家目錄下的受保護路徑不會被排除，仍會嘗試開啟，只靠 1.5 秒上限擋下（上表 openTimeouts=1）。應改用 `getpwuid(getuid())->pw_dir`。
3. 同一個 `HOME` 也使預設的 `~/Movies` 在現役服務中不存在，因此服務只會看到程序映射中的檔案，candidateBytes 為 0。

卡住的子資料夾是 `~/Movies/TV`（Apple TV 資料庫）；`~/Movies` 其他第一層子資料夾列出時都沒有卡住。

---

# 第三次嘗試：main `d62642b`（2026-12-23）

**結果：測試與兩種環境的實測都通過，但沒有部署。現役服務已由另一個工作階段換成更新的 main `b87f5e8`（唯讀，回收停用）。本次沒有換檔，也沒有重啟。**

單元測試（現役 strata-control python）：13 項通過。

| `plan()` 環境 | 回應 | 耗時 | candidateBytes | openTimeouts | dirTimeouts |
|---|---|---|---|---|---|
| 一般 shell | 200 | 2.4 s | 0 | 0 | 0 |
| 模擬現役服務（`HOME=.../candidate/home`） | 200 | 2.4 s | 0 | 0 | 0 |

## 停下的原因

- 14:20 起現役 `serve/` 的檔案被替換，14:27:08 服務重啟（pid 9133 → 32999）。不是本紀錄的部署腳本所為。
- 8 個檔案逐一比對，全部等於 main `b87f5e8`。
- `b87f5e8` 讓 `/mac-memory/reclaim/plan` 與 `/mac-memory/reclaim` 一律回 403（`DIRECTOR_LOCAL_AUTH_REQUIRED`），並停用 UI 的兩個按鈕。
- 部署 `d62642b` 會退回較舊版本並重新開放這兩個入口，也不符合原本「現役檔案須與備份一致」的前置條件。

14:33 前後讀回：`/health` 200、四槽 idle、context 262144、swapouts 132566219（未增加）；設定檔、引擎執行檔、LaunchAgent SHA 不變。
