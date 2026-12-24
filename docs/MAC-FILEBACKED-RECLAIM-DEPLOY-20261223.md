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

---

# 第四次：main `2ffbf70`（2026-12-23）

**結果：部署成功，驗收全部通過。現役 8080 為 `2ffbf7026bfe50ab28ab5fd9d6ce0c9cec8f47ca`，預覽與回收入口已開放。本次只重啟一次。**

部署前：單元測試 16 項通過；現役 8 個檔案等於 main `817b855`，已完整備份。

| `plan()` 環境（換檔前） | 回應 | 耗時 | candidateBytes | openTimeouts | dirTimeouts |
|---|---|---|---|---|---|
| 一般 shell | 200 | 2.5 s | 16384 | 0 | 0 |
| 模擬現役服務（`HOME=.../candidate/home`） | 200 | 2.5 s | 0 | 0 | 0 |

| 時間（CST） | 事件 |
|---|---|
| 15:09:26 | 重查 origin/main 為 `2ffbf70`；服務 PID 未變 |
| 15:09:27 | 8 個檔案複製並核對 SHA |
| 15:09:57 | 連續 30 秒閒置，送 SIGTERM，約 2 秒全部正常退出（未用 SIGKILL） |
| 15:10:04 | `launchctl kickstart` 後 `/health` 200、四槽 idle（pid 32999 → 48673） |
| 15:10:27 | 驗收完成 |

| 驗收項目 | 結果 |
|---|---|
| `/health` | 200 |
| 四槽 | 4 槽 idle，context 262144；engine 欄位與啟動參數無差異 |
| `/metrics?memory_ledger=1` | 有 memoryLedger |
| `POST /mac-memory/reclaim/plan` | 200，約 2 秒；`ALREADY_ABOVE_THRESHOLD`，candidateBytes 0，openTimeouts 0，dirTimeouts 0 |
| swapouts／pressure | 132566219 → 132566219（+0）／1 |
| 設定檔、引擎執行檔、LaunchAgent SHA | 不變 |
| 其他受保護程序 PID 與啟動時間 | 不變 |

沒有按 Reclaim，也沒有 POST `/mac-memory/reclaim`；實際回收在現役服務上尚未驗證。

## 部署的 SHA-256

```
80a104064059e8abe1029f51b8af5a98574bf48b94485b42d04264208810bcb0 server.py
30580833d71275e44908aa2e29b31b461990c643124e4c81fb101271c6ddfa80 web/index.html
7ba972763ee968942acf86b7b8f455778b6507b6b41e5461cc16d1dfe8519ae6 web/app.js
1308ee4aeaa660c33d48c447e861adae34a0b89744a9f90d92d47650e51942f1 server_parts/mac_filebacked_reclaim.py
09fdb549ca44dd67afd86bbc28b522829235f34eec04f3982cf71787e6be0115 fbr/fbr_census.c
d4903ca052b34c2737868d3949a3c880be853c168d1c30aa8b45558b5e4ba9ef fbr/fbr_evict.c
7bfd26798781510ab6f32953a683e479b5976b4daada0a37b20749bc8600ea00 fbr/fbr_common.h
97faed8dabfd69c37c9e297d5fccd02af291221bc884dbd05f62ce81d2816a46 fbr/fbr_plan.py
```

## 部署前 SHA-256（`817b855`，備份）

```
ccac8404e7657686f6bebeaa059d4c3b961c52cf9e466bd55a8c97e5eb7f7f5a 644 server.py
8d8fb8a651a9b3ca8e280ce5d280d2a6d689a6a6e55d2ce197e5b2e90be45803 644 web/index.html
42e4ce28b883041099903a0c45c327bc01e9fdbe9f13a466dc74147426c15ce3 644 web/app.js
1308ee4aeaa660c33d48c447e861adae34a0b89744a9f90d92d47650e51942f1 644 server_parts/mac_filebacked_reclaim.py
09fdb549ca44dd67afd86bbc28b522829235f34eec04f3982cf71787e6be0115 644 fbr/fbr_census.c
d4903ca052b34c2737868d3949a3c880be853c168d1c30aa8b45558b5e4ba9ef 644 fbr/fbr_evict.c
7bfd26798781510ab6f32953a683e479b5976b4daada0a37b20749bc8600ea00 644 fbr/fbr_common.h
97faed8dabfd69c37c9e297d5fccd02af291221bc884dbd05f62ce81d2816a46 644 fbr/fbr_plan.py
```

---

# 第五次：main `ea35286`（2026-12-23）

**結果：換檔前停下。沒有換檔、沒有重啟、沒有執行回收。現役 8080 仍是 `2ffbf70`。**

- 單元測試 33 項通過；`/usr/bin/clang` 編譯 `fbr_procs.c` 通過；origin/main 為 `ea35286`。
- 唯讀 `survey()`：5.4 s，看到 517 個程序，47 個受保護；候選 0、跳過 0（固定清單的程式目前都沒有在執行）。
- 唯讀 `plan()`：200，2.1 s，candidateBytes 0，openTimeouts 0，dirTimeouts 0。

## 停下的原因：I3 閒置判斷的 CPU 單位錯誤

`fbr_procs.c` 把 `pti_total_user + pti_total_system` 當成 ns 輸出，但它是 mach absolute time（本機 24 MHz，1 單位約 41.7 ns）。
以吃滿一顆核心的測試程序實測，工具只回報 **2.40%**。2% 門檻實際約等於 83% 的一顆核心，忙碌中的程式可能通過 I3 而被 SIGTERM。

修正在分支 `fix/idle-reclaim-cpu-timebase`（以 `ea35286` 為底，用 `mach_timebase_info` 換算，並新增實測測試）。
修正後同一測試量到 100.03%，34 項測試通過。尚未合入 main，也尚未部署。

---

# 第六次：main `8ecf092`（2026-12-23）

**結果：部署成功，真實回收驗收通過。現役 8080 為 `8ecf09269b32fedb448919598d28982216fd02c9`。只重啟一次，未用 SIGKILL。**

部署前：34 項測試通過；`fbr_procs.c` 編譯通過；吃滿一顆核心的測試程序量到 99.95%；`survey()` 5.2 s、候選 0、跳過 0；`plan()` 200、1.8 s、candidateBytes 0、openTimeouts 0、dirTimeouts 0。現役檔案等於 `2ffbf70`，已備份。

| 時間（CST） | 事件 |
|---|---|
| 15:27:05 | 重查 origin/main 為 `8ecf092`，6 個檔案複製並核對 SHA |
| 15:27:36 | 連續 30 秒閒置，送 SIGTERM，約 2 秒全部正常退出 |
| 15:27:43 | `launchctl kickstart` 後 `/health` 200、四槽 idle（pid 48673 → 55523） |
| 15:28:05 | 部署驗收完成：memoryLedger 有、plan 200、engine 欄位無差異、swapouts +0、pressure 1、設定檔／引擎／LaunchAgent SHA 不變 |
| 15:28:23 | 真實回收一次 |

## 真實回收：`POST /mac-memory/reclaim/run`（一次，200）

目標為自建的 `~/Movies/strata-reclaim-acceptance/` 2 GiB 控制檔，事前確認沒有程序開著。

| 項目 | 結果 |
|---|---|
| 控制檔快取（mincore） | 100.00% → 0.00% |
| releasedBytes | 2147483648（2.000 GiB） |
| fileCacheDroppedBytes | 2147483648，1 個檔案，stop `PLAN_END` |
| programsReleasedBytes | 0；programs 空、skipped 空（清單上的程式都沒在執行） |
| strict free | 42949066752 → 45009928192（+2060861440，1.919 GiB，全機） |
| evict 前後 strict free 差 | 1.997 GiB |
| elapsedS | 8.22 |
| swapouts／pressure | +0／1 |
| receipt | `20261223-152823-run-20261223-152823.jsonl`、`20261223-152831-run-20261223-152823.jsonl` |

控制檔與資料夾已刪除。回收前後 Strata 與受保護程式原有程序的 PID、啟動時間都不變；ChatGPT 於 15:28:25 自行新增兩個子程序（node、node_repl）。之後 `/health` 200、四槽 idle、context 262144。

未驗證：釋放閒置 AI 程式（卸載 API、SIGTERM）在實機上沒有目標可測。

已知小問題：主回執的兩筆 vm 紀錄 tag 都是 `procs`，不是 `run_before`／`run_after`（`{"tag": ..., **vm}` 被後者覆蓋）。數值與順序正確。

## 部署的 SHA-256

```
07714a0f7ec117e698b91093d11aa1616ce30bdddc5203f58474ee297e74f703 server.py
654616f7902af31ea70ec3203bba61703914940e255a50120bc27c4f66a627f3 web/index.html
12ec1bbf37c2303a694311ca8f90b125ce8e1237fca6fe8d3b7551b49ccd5932 web/app.js
d078628c782b290b354d040758f366eb0be4febfb70521604639a3ec171bc479 server_parts/mac_filebacked_reclaim.py
47151d5266ab3904b580ab11908ae895997e0520416daa3065edfcbe642f3d3c server_parts/idle_ai_reclaim.py
8f8fa250bd903b7d79ea0d003cb8c8308b1ef2fd27a5707aed0870320b2b60fa fbr/fbr_procs.c
```

`fbr_census.c`、`fbr_evict.c`、`fbr_common.h`、`fbr_plan.py` 與 `2ffbf70` 相同，未更換。

## 部署前 SHA-256（`2ffbf70`，備份）

```
80a104064059e8abe1029f51b8af5a98574bf48b94485b42d04264208810bcb0 644 server.py
30580833d71275e44908aa2e29b31b461990c643124e4c81fb101271c6ddfa80 644 web/index.html
7ba972763ee968942acf86b7b8f455778b6507b6b41e5461cc16d1dfe8519ae6 644 web/app.js
1308ee4aeaa660c33d48c447e861adae34a0b89744a9f90d92d47650e51942f1 644 server_parts/mac_filebacked_reclaim.py
ABSENT - server_parts/idle_ai_reclaim.py
ABSENT - fbr/fbr_procs.c
```

---

# 第七次：main `b27831c`（2026-12-23）

**結果：部署成功，真實回收驗收通過。現役 8080 為 `b27831c86e8c8cf3867ab2c4cbd48bc2d36ad707`。只重啟一次，未用 SIGKILL。**

部署前：35 項測試通過；`fbr_procs.c` 編譯通過；`survey()` 5.4 s、候選 0、跳過 0；`plan()` 200、2.1 s、candidateBytes 0、openTimeouts 0、dirTimeouts 0。現役檔案等於 `8ecf092`，已備份。

| 時間（CST） | 事件 |
|---|---|
| 15:39:46 | 重查 origin/main 為 `b27831c`，2 個檔案複製並核對 SHA |
| 15:40:17 | 連續 30 秒閒置，送 SIGTERM，約 2 秒全部正常退出 |
| 15:40:24 | `launchctl kickstart` 後 `/health` 200、四槽 idle（pid 55523 → 60421） |
| 15:40:46 | 部署驗收完成：memoryLedger 有、plan 200、engine 欄位無差異、swapouts +0、pressure 1、設定檔／引擎／LaunchAgent SHA 不變、其他受保護程序不變 |
| 15:40:49 | 真實回收一次 |

## 真實回收：`POST /mac-memory/reclaim/run`（一次，200）

| 項目 | 結果 |
|---|---|
| 主回執 vm 標籤 | `run_before`、`run_after`（已修正） |
| 控制檔快取（mincore） | 100.00% → 0.00% |
| releasedBytes／fileCacheDroppedBytes | 2147483648／2147483648，1 個檔案，stop `PLAN_END` |
| programs／skipped | 皆為空（清單上的程式都沒在執行） |
| strict free（全機） | 36282908672 → 38521405440（+2238496768，2.085 GiB） |
| elapsedS | 7.73 |
| swapouts／pressure | +0／1 |
| receipt | `20261223-154049-run-20261223-154049.jsonl`、`20261223-154056-run-20261223-154049.jsonl` |

控制檔與資料夾已刪除。Strata 與受保護程式的 PID、啟動時間在回收前後完全相同。之後 `/health` 200、四槽 idle、context 262144。

未驗證：釋放閒置 AI 程式在實機上仍沒有目標可測；`launchctl list` 失敗的處理只有單元測試。

## 部署的 SHA-256

```
834a91a8a5ec8af15fb6961021b81d877a79a4432759198eda30936115f3a01e server_parts/mac_filebacked_reclaim.py
453b62a50a0317af207be301c2f45175e4ec94ba124d1d2ff2f59c8ccef787ba server_parts/idle_ai_reclaim.py
```

其餘檔案與 `8ecf092` 相同，未更換。

## 部署前 SHA-256（`8ecf092`，備份）

```
d078628c782b290b354d040758f366eb0be4febfb70521604639a3ec171bc479 644 server_parts/mac_filebacked_reclaim.py
47151d5266ab3904b580ab11908ae895997e0520416daa3065edfcbe642f3d3c 644 server_parts/idle_ai_reclaim.py
```

---

# 第八次：R5，main `5bedd05`（2026-12-23）

**結果：部署成功，H3 兩次都 exit 0。但 Reclaim 本身沒有釋放任何東西，且發現 census 走訪家目錄會自己丟掉未開啟檔案的快取（見「重要發現」）。**

## 換檔前
- 4 個測試檔全過（機上沒有 pytest，以服務自帶 Python 的 unittest 執行）；4 個工具編譯 0 警告。
- `plan()` 唯讀，未見權限詢問：

| 環境 | 秒 | examinedFiles | namedFiles | walkStoppedByTimeLimit | open／dir timeouts | candidateBytes | admission |
|---|---|---|---|---|---|---|---|
| shell | 19.6 | 15618 | 86 | false | 0／0 | 161447936 | NOT_ENOUGH（當時另有一個 H3 在跑） |
| 模擬服務 | 17.2 | 15605 | 86 | false | 0／0 | 470482944 | READY_NOW |

H3 模型資料夾 16 個檔、157.6 GiB 都有列入，常駐量讀到 0。

## 換檔
- 18:20:31 SIGTERM，約 2 s 全部退出；18:20:38 `/health` 200、四槽 idle；pid 60421 → 22492，只重啟一次，未用 SIGKILL，未回滾。
- `POST /mac-memory/admission` 200（0.59 s，READY_NOW）；`POST /mac-memory/reclaim/plan` 200（17.0 s）。
- 設定檔、引擎、LaunchAgent SHA 不變；engine 欄位無差異；其他受保護程序 PID 與啟動時間不變。

## 驗收 A、B（GiB，中位數）

| 階段 | free | speculative | file-backed | wired | 壓縮器 | Strata footprint／wired | /health p50／p95 ms |
|---|---|---|---|---|---|---|---|
| A pre | 47.12 | 0.09 | 13.27 | 38.81 | 0.62 | 24.68／15.69 | 2.1／2.6 |
| A pre_reclaim | 47.36 | 0.06 | 13.22 | 38.81 | 0.62 | 24.75／15.69 | 1.8／2.4 |
| A during（free 最低 17.03） | 45.49 | 0.07 | 13.58 | 39.69 | 0.62 | 24.75／15.69 | 1.4／2.0 |
| A post | 22.50 | 24.52 | 38.10 | 38.81 | 0.62 | 24.75／15.69 | 1.8／2.6 |
| A post_reclaim | 46.70 | 0.12 | 13.80 | 38.82 | 0.62 | 24.75／15.69 | 1.5／2.3 |
| B pre | 45.88 | 1.43 | 14.70 | 38.80 | 0.62 | 24.74／15.69 | 2.1／3.3 |
| B pre_reclaim | 47.41 | 0.04 | 31.85 | 4.18 | 0.62 | 24.64／0 | 1.6／2.7 |
| B during（free 最低 13.70） | 43.32 | 0.12 | 32.39 | 5.55 | 0.62 | 24.64／0 | 1.1／2.0 |
| B post | 19.71 | 24.58 | 56.85 | 4.25 | 0.62 | 24.64／0 | 1.1／2.1 |

全程 swapouts +0、pressure 最大 1。

| 項目 | A | B |
|---|---|---|
| H3 exit／秒／峰值 footprint | 0／20.2／5.65 GiB | 0／21.1／6.79 GiB |
| H3 記憶體訊息 | 自身閘門每次都通過，無 OOM | 同左 |
| Reclaim（前） | 釋放 0，`NOT_NEEDED_FOR_GOAL`，strict free 23.35 → 47.36 | 釋放 0，`NOT_NEEDED_FOR_GOAL`，46.57 → 47.41 |
| Reclaim（後） | 釋放 0，`NOT_NEEDED_FOR_GOAL`，47.40 → 46.70 | 未要求 |
| admission | 四次皆 READY_NOW | 三次皆 READY_NOW |
| Metal 配置 24 GiB | 三次皆 100%，每 GiB 中位 48.3／47.9／48.3 ms | 未要求 |
| 8-token 推理探測 | 0.167／0.067（H3 執行中）／0.066／0.065 s | 未要求 |

A 的「23.35 → 47.36」是配置探測剛結束、24 GiB 還沒歸還完，不是 Reclaim 的效果。

## 重要發現：census 的家目錄走訪會丟掉快取
- A 的 H3 結束後，speculative 穩定停在 24.5 GiB 達 60 s；接著的 admission（含 census）一跑完，strict free 就從 22.5 回到 47.4 GiB，當時 Reclaim 尚未執行。
- B 之後的 census 自身紀錄：開始 strict free 6.81、file-backed 72.59；結束 47.59、31.81。
- 控制實驗（2 GiB 自建檔）：只掃該資料夾兩次，快取維持 100%；接著只對家目錄 `lstat` 809445 個檔（5.7 s，不跑 census），快取變 0%。`kern.num_recycledvnodes` 增加約 64 萬，`kern.num_vnodes` 已達上限 263168。
- 判讀：走訪大量檔案使 vnode 回收，沒有程式開著的檔案連同快取一起被丟。
- 影響：`plan` 與 `admission`（census=true）標示唯讀，實際會清掉全機未開啟檔案的快取，不受預算、`h3_warm`、`never_evict` 約束，也沒有回執；常駐量在丟掉之後才量，所以候選幾乎是 0。

## 限制
- 逐檔回收對 H3 殘留快取是否有效，這次**沒有證明**。
- 配置成功與連續 H3 成功，發生在快取已被走訪丟掉之後，不能歸功於 Reclaim。
- 本機另有其他人啟動的 H3：一個與 A 最後約 22 s（post_reclaim 的最後一次 admission、配置與推理探測）重疊；一個與 B 的 H3 全程及 post 大部分重疊。A 與 B 之間也隔了約 67 s 等它結束。B 的數字因此受干擾。

## 部署的 SHA-256

```
0cd1d28b86f37c02c3bd44198f299aa270d0725e718a2c046d62860af113344e server_parts/mac_memory_admission.py
ae0f241af7cf8cd72c7731a83f49af769c75c48db7a377e3e90d622ca4db2b18 server_parts/mac_filebacked_reclaim.py
e49459340691da5b0654bcc273119887c151ceb1044786ca96aee3310b0a1146 fbr/fbr_common.h
63bbc5546c4c02dea9a9eb3528d23bf55ddc6de7785b6fa0c55be4bfacc56b91 fbr/fbr_census.c
303fbd8789874c11b9bb3b149fc101ebba8f0a8bb616457d054c474b3afe816e fbr/fbr_procs.c
3eabebc2b4a58266c9f686fc1eb617c40a3ca8eb3a3c3a66c4782e629e8dcad7 fbr/fbr_alloc_probe.m
bd5828daf812581732f907f043aafa10b2f4b0ffe9db2082946eb850ca4a363f fbr/fbr_h3_measure.py
0d2c8ad6c0f669e73cf5fc57225cefe4d04101bbf5071d6b572daabb49c589dd web/index.html
4c1e70a1aac9144b88ab7a5626113d166fbd86c089b314992601a3da64b88ee5 web/app.js
d7408af1cb4c650207b862be7f6192d75bbd8cb07e75d77e470de60f14a145f8 server.py
```

## 部署前 SHA-256（`b27831c`，備份）

```
ABSENT server_parts/mac_memory_admission.py
834a91a8a5ec8af15fb6961021b81d877a79a4432759198eda30936115f3a01e server_parts/mac_filebacked_reclaim.py
7bfd26798781510ab6f32953a683e479b5976b4daada0a37b20749bc8600ea00 fbr/fbr_common.h
09fdb549ca44dd67afd86bbc28b522829235f34eec04f3982cf71787e6be0115 fbr/fbr_census.c
8f8fa250bd903b7d79ea0d003cb8c8308b1ef2fd27a5707aed0870320b2b60fa fbr/fbr_procs.c
ABSENT fbr/fbr_alloc_probe.m
ABSENT fbr/fbr_h3_measure.py
654616f7902af31ea70ec3203bba61703914940e255a50120bc27c4f66a627f3 web/index.html
12ec1bbf37c2303a694311ca8f90b125ce8e1237fca6fe8d3b7551b49ccd5932 web/app.js
07714a0f7ec117e698b91093d11aa1616ce30bdddc5203f58474ee297e74f703 server.py
```

---

# 第九次：R5 修正，main `3066cd0`（2026-12-24）

**結果：部署成功，驗收 A 通過。H3 結束後的 Reclaim 逐檔釋放 25.69 GiB 並有回執，strict free 13.06 → 38.75 GiB。上一節「Reclaim 釋放 0」的原因（家目錄走訪清掉快取）已排除。**

## 換檔前
- 4 個測試檔全過（20＋5＋14 項，另 `fbr_h3_measure` OK；以服務自帶 Python 的 unittest 執行）；4 個工具編譯 0 警告。
- `plan()`（全新的暫存 fbr home，沒有 `protect.json`，走程式預設值）；tccd 紀錄中未見權限詢問：

| 環境 | 秒 | walkEntries | examinedFiles | namedFiles | candidateBytes | open／dir timeouts | admission |
|---|---|---|---|---|---|---|---|
| shell | 9.7 | 2 | 1012 | 99 | 2719891456 | 0／0 | READY_KERNEL_DROPS_CACHE |
| 模擬服務 | 9.0 | 2 | 1012 | 99 | 2719891456 | 0／0 | READY_KERNEL_DROPS_CACHE |

- 控制實驗：2 GiB 控制檔讀進快取，census 沒有打開過它。`plan()` 前 100%，shell 那次後 100%，模擬服務那次後 100%（131072/131072 頁）。

## 換檔
- 12:27:51 SIGTERM，約 2 s 全部退出；12:27:58 `/health` 200、四槽 idle；pid 22492 → 95820，只重啟一次，未用 SIGKILL，未回滾。
- 與前一版相比只有 `fbr/fbr_census.c`、`server_parts/mac_filebacked_reclaim.py` 改變。
- `POST /mac-memory/admission` 200（0.09 s，READY_NOW）；`POST /mac-memory/reclaim/plan` 200（8.9 s，walkEntries 2）。
- 設定檔、引擎、LaunchAgent SHA 不變；engine 欄位無差異；換檔前後受保護程序相同；swapouts +0。
- 現役機的 `protect.json` 仍有 `discover_roots: []`（與新預設相同）。

## 驗收 A（GiB，中位數）
全程只有本次的 H3 在跑，沒有重疊。

| 階段 | free | speculative | file-backed | wired | 壓縮器 | Strata footprint／wired | /health p50／p95 ms |
|---|---|---|---|---|---|---|---|
| pre | 42.53 | 0.13 | 19.54 | 38.66 | 1.79 | 24.68／15.69 | 2.2／3.0 |
| pre_reclaim | 42.55 | 0.13 | 19.54 | 38.63 | 1.79 | 24.75／15.69 | 1.7／1.8 |
| during（free 最低 11.06） | 40.69 | 0.13 | 19.89 | 39.38 | 1.79 | 24.75／15.69 | 1.3／1.8 |
| post | 14.01 | 24.59 | 44.41 | 41.80 | 1.79 | 28.38／18.83 | 1.6／2.5 |
| post_reclaim | 38.75 | 0.14 | 18.73 | 41.63 | 1.79 | 29.31／18.83 | 1.6／2.5 |

全程 swapouts +0、pressure 最大 1。

| 項目 | 結果 |
|---|---|
| H3 | exit 0，20.2 s，峰值 footprint 6.69 GiB，自身閘門每次都通過，無記憶體錯誤訊息 |
| Reclaim（前） | 釋放 0，`NOT_NEEDED_FOR_GOAL`（strict free 已足夠）。帳面 18.51 → 42.64 是配置探測的 24 GiB 正在歸還，不是釋放量 |
| Reclaim（後） | 釋放 25.69 GiB（6 個檔），`BUDGET_REACHED`，清檔 3.5 s、含掃描共 17.6 s |
| post 的 admission | 候選 28392955052 B（26.4 GiB），預算 27004059648 B，READY_NOW |
| admission | 四次皆 READY_NOW |
| Metal 配置 24 GiB | 三次皆 100%，每 GiB 中位 47.9／47.1／47.8 ms |
| 8-token 推理探測 | 0.149／0.062（H3 執行中）／0.157／0.113 s |

## 補充：同日 `5bedd05` 只改設定的重跑（未重啟，無重疊）
`protect.json` 設 `discover_roots: []` 後，H3 前釋放 39.9 GiB（strict free 1.93 → 42.31）、H3 後釋放 24.8 GiB（13.50 → 38.39），H3 exit 0，22.2 s。配置探測在回收前 0%（為保留 8 GiB 而停止），回收後兩次皆 100%。

## 尚待處理
- H3 後 strict free 只有 13–14 GiB，admission 仍為 READY_NOW，因為把 speculative 計入可用；H3 自身閘門要 36.22 GiB strict free。依此推論直接再跑會被擋（未實測），應先執行 Reclaim。
- H3 後回收到 38.75 GiB，只比 H3 閘門多約 2.5 GiB。
- 後段 Reclaim 也丟掉 8080 視覺模型檔的磁碟快取（0.84 GiB）：視覺引擎沒有開著該檔，模型已在它自己的記憶體內，執行中的服務不受影響；下次啟動要重新讀檔。
- 驗收 B（連續兩次 H3）未在這版重跑。

## 部署後 SHA-256（有變動的檔案；其餘 8 個與第八次相同）

```
cea7024c28d53dd1bc5d6b454f44124e998ea78844812e34a6b8b6fd152d532c server_parts/mac_filebacked_reclaim.py
b2bc2a89a5a8d2f6e33b467497efc7307d295efbabddfa30bffb2251ce4b57e1 fbr/fbr_census.c
```
