# Mac Studio File-backed 智慧回收 R4 研究報告

日期：2026-12-23。分支：`liuxb99/strata` `research/mac-filebacked-reclaim-r4`（起點 main `388b556`）。只新增文件與工具；主線、Strata 8080、Director、門檻都沒動。

## 0. 先說限制

本輪無法連上 Mac Studio（Remote Control 清單只有 debian、O87、ODA、UL7）。所以：機制研究以 Apple 原始碼查核；實機部分沿用 R21／R22 已量到的數據；新的實機實驗（E0–E3）全部 **NOT_VERIFIED**，工具與操作手冊已備好。

## 1. 結論

1. **71.98 GiB 的 File-backed 不是一整塊可回收記憶體。** 其中約 18.55 GiB 是 Strata 閒置時放回 file-backed 的模型頁（R22 實測同一檔案映射 1,215,967 頁），回收它就是傷 Strata。其餘約 **53.4 GiB** 不屬於 Strata 模型映射，組成未知。（INFERRED，E0 量）
2. **macOS 有一個能精準丟掉「單一檔案快取」的機制，且不需 root：** 對檔案做 `mmap`＋`msync(MS_INVALIDATE)`。XNU 原始碼顯示它只丟 clean 頁、dirty 頁先寫回、wired 頁不動、檔案內容不變。（SOURCE，01 §3）
3. **只要先確認檔案沒有任何程序在映射或寫入，這個機制就碰不到 Strata。** Strata 的 KV 是匿名頁，模型檔被 Strata 映射，兩者都在保護範圍內。（SOURCE＋INFERRED）
4. **讓 macOS 自己回收不安全：** 原始碼顯示 kernel 會保留約 37% 可用記憶體的檔案快取（以你的讀數約 45 GiB），從檔案快取大約只會先拿 26.9 GiB，剩下 8.5 GiB 改去壓縮匿名頁，而且挑檔案時不分擁有者。缺口是 35.37 GiB。（SOURCE＋INFERRED，01 §4）
5. **purge、memory_pressure、madvise 都不適合：** purge 需要 root、清掉包含 Strata 模型在內的所有快取；memory_pressure 靠擠壓整機；madvise 不能用在別的程序，`MADV_DONTNEED` 也不釋放。（SOURCE，01 §5）
6. **可行性的關鍵數字：** 要讓 strict free 從 0.85 到 36.22 GiB，需要從那 53.4 GiB 裡找到約 37.4 GiB（缺口＋2 GiB 回填餘量）「沒人在用的 clean 快取」，約 70%。做得到與否取決於 E0。

## 2. 最佳方案與備選

| | 方案 | 狀態 |
|---|---|---|
| 最佳 | **A：定向逐檔失效**（只對無人映射、無人寫入、無 dirty、非受保護的檔案；由 Director 在租約內執行，有預算、有中止條件、逐檔收據） | 原始碼已查核；真機待 E1–E3 |
| 備選 | **B：擁有者正常退出＋A**（7836 舊 H3、7859 Draw Things 等，逐一經你同意；退出後它的檔案頁仍在快取，要再做 A 才變 free） | 待 E0 看 M 類有多少 |
| 配套 | **I：大檔 I/O 改用 F_NOCACHE**，降低快取回填 | 建議，另案實作 |

比較表見 `02-方案比較.md`。

## 3. 交付內容

| 檔案 | 內容 |
|---|---|
| `01-機制研究.md` | XNU／UBC／APFS／Metal 回收機制，逐條附原始碼行號 |
| `02-方案比較.md` | 10 種方案的安全性、效果、性能比較 |
| `03-實驗設計與Runbook.md` | E0–E3 指令、PASS 條件、中止與回滾 |
| `04-Monitor-Director整合設計.md` | 欄位對應、准入流程、收據格式、失敗處理 |
| `05-驗證狀態.md` | 已驗證／未驗證／不建議 |
| `evidence/sources.md` | 原始碼雜湊、行號、文件連結 |
| `tools/fbr_census.c` | 唯讀：逐檔快取量、dirty 量、誰在映射／寫入 |
| `tools/fbr_plan.py`＋測試 | 唯讀：分 X／P／W／M／B／O／D／C 八類、算缺口與預算 |
| `tools/fbr_evict.c` | 預設 dry-run；`--execute` 必須帶租約 id；逐檔失效＋收據 |
| `tools/fbr_sample.sh`、`strata_probe.sh` | 唯讀 1 Hz 取樣、Strata 健康探針 |
| `tools/fbr_e0_readonly.sh`、`fbr_trial.sh` | E0 一鍵唯讀；E1–E3 需 `FBR_USER_APPROVED` |

工具驗證：兩個 C 程式交叉編譯為 macOS arm64 執行檔，`-Wall -Wextra` 無警告；`fbr_plan.py` 6/6 測試 PASS；取樣腳本的解析以你的讀數驗證一致。真機執行 NOT_VERIFIED。

## 4. 需要你決定

| 編號 | 決策 |
|---|---|
| D-R4-1 | Mac 連線方式：開 Remote Control 讓我直接跑 E0，或由你／Muse 執行 `fbr_e0_readonly.sh` 並回傳 `E0_SHARE.json` |
| D-R4-2 | 填 `fbr_protect.json`：Strata 模型資料夾、H3 模型資料夾、受保護程序名（目前列 Strata、ChatGPT、Hermes、Parsec、Tailscale、Director、RDC） |
| D-R4-3 | E0 要掃哪些資料夾（模型、checkpoint、Draw Things、影片輸出、下載） |
| D-R4-4 | E0 結果出來後，是否同意 E1（只動自建 2 GiB 控制檔） |
| D-R4-5 | E1 通過後，E2／E3 的時段（建議 Strata 閒置時） |

R3 的 D-R3-3（7836、7859 是否正常結束）與 G4-1（mmh3 硬閘把 speculative 算成 free）仍未處理；第二項在 Director 正式接上回收流程前必須先修。
