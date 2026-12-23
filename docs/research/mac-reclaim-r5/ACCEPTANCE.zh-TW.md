# R5 Reclaim 實機驗收與部署步驟 / On-device acceptance and deploy (Mac)

對象：在 Mac 上執行部署與驗收的代理。候選版本 `feat/mac-reclaim-r5`（之後快轉進 main）。公開 repo：原始資料（路徑、log、CSV）只留本機；推上 GitHub 的紀錄只放彙總數字。

## 0. 不變的規則
- 不中斷正常推理：只在 Strata 所有 slot 閒置、且最近 3 分鐘沒有請求時重啟；只用原本的啟動器；只重啟一次；不用 SIGKILL。
- 受保護程式不動：Strata、Parsec、Tailscale、Hermes Gateway、RDC、Director、ChatGPT、Muse。
- 備份現役檔案；任何一步驗收失敗就自動回滾並確認 /health 200。
- 不繞過任何安全閘：H3 若被自己的記憶體閘門擋下，照實記錄，不改參數重跑。

## 1. 換檔前（不動服務）
1. 在部署 checkout 取得候選 SHA，確認 `git rev-parse HEAD`。
2. `python3 -m pytest -q terminal/serve/test_mac_filebacked_reclaim.py terminal/serve/test_mac_memory_admission.py terminal/serve/test_idle_ai_reclaim.py terminal/serve/test_fbr_h3_measure.py`
3. 以 `/usr/bin/clang -O2 -Wall` 編譯 `fbr_census.c`、`fbr_evict.c`、`fbr_procs.c`；`fbr_alloc_probe.m` 用 `clang -O2 -fobjc-arc -framework Metal -framework Foundation`。報警告數。
4. 以暫存 `STRATA_FBR_HOME` 在 shell 與模擬服務環境（服務的 HOME）各跑一次 `MacFileBackedReclaim().plan()`（唯讀），兩者都要 < 90 s。報：耗時、examinedFiles、namedFiles、walkStoppedByTimeLimit、openTimeouts、dirTimeouts、candidateBytes、admission.verdict；有沒有跳出任何權限詢問；H3 模型資料夾的檔案是否被列入（只報件數與 GiB）。
5. `POST /mac-memory/admission` 此時還不存在（舊服務），略過。

## 2. 換檔與重啟
1. 確認 `origin/main` 已含候選 SHA；還沒有就每 60 s fetch 一次，最多等 30 分鐘。
2. 等 Strata 閒置（見規則），備份、換上變更檔（server.py、server_parts/mac_filebacked_reclaim.py、server_parts/mac_memory_admission.py、fbr/*、web/index.html、web/app.js）、重啟一次。
3. 驗收：/health 200、4 個 slot 閒置、`POST /mac-memory/admission`（JSON）200、`POST /mac-memory/reclaim/plan` 200 且 < 90 s。失敗就回滾。

## 3. 驗收 A：一次 H3 22 幀的前、中、後
- 工作：上次唯讀探測找到的 H3 22 幀腳本（512×288、22 幀、4 步、seed 43、pose）。輸出改到新的資料夾，不覆蓋既有成品；確認沒有別的 H3 正在跑。
- 指令：`python3 -I terminal/serve/fbr/fbr_h3_measure.py --out <新資料夾>/A --job '<H3 指令>' --reclaim-before --reclaim-after --reclaim-goal h3 --alloc-probe-gib 24 --keep-free-gib 8 --chat-probe --pre-s 30 --post-s 60 --alloc-bin <編好的 fbr_alloc_probe>`

## 4. 驗收 B：緊接著再跑一次
- 同一工作，只加 `--reclaim-before`，看連續兩次 H3 是否都能配置成功。

## 5. 回報
部署 SHA 與 pid 變化；每階段（pre、pre_reclaim、during、post、post_reclaim）的 free、speculative、file-backed、wired、壓縮器、Strata footprint/wired、/health p50/p95、swapouts 差、pressure 最大值；每次 Reclaim 的釋放量與 strict free 前後、fileCache.stop；admission 判定；配置探測的成功比例與每 GiB 中位耗時；H3 的 exit code、秒數、記憶體相關訊息；推理探測秒數。把同樣的彙總（不含路徑）寫到 `deploy/mac-filebacked-reclaim-20261223` 分支。
