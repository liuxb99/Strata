# Mac Studio 記憶體實機調研暨 R3 G3／G4 規劃（中文報告）

日期：2026-12-22。分支：`liuxb99/Strata` `research/mac-memory-r3-g3g4`（起點 R2 `40f0f34`）。只新增文件與唯讀工具；沒有修改任何產品程式、沒有部署、沒有碰 Strata 8080、沒有終止任何程序、沒有修改 GPU 系統限制、36.22 GiB 門檻不變。

## 1. 先說限制

**本輪連不上 Mac Studio。** Remote Control 只看到 debian、O87、ODA、UL7 四台；本 session 也沒有 remote-devices／computer-use 工具。因此：

- 所有實機量測（記憶體分布、Metal 限額、`iogpu.wired_limit_mb` 現值、程序盤點）一律 **NOT_VERIFIED**。
- 改交付可直接在 Mac 上執行的唯讀工具（`tools/`），以及完整的判讀規則、驗收標準與回滾方式。
- 原始碼審查與規格照常完成。

## 2. 主要結論

| # | 結論 | 判定 | 依據 |
|---|---|---|---|
| 1 | 36.22 GiB＝`--vram-budget 23`＋ControlNet checkpoint 4.22＋pool 1＋保護 8。它是「啟動前全機 strict free」，不是 Metal 可配置量 | PASS（SOURCE） | `mmh3 src/metal.rs:357` |
| 2 | Metal `recommendedMaxWorkingSetSize` 是每程序建議上限（128 GB 機型約 96 GiB，NOT_VERIFIED），與目前實體空閒無關；H3 真正卡在 strict free | SOURCE＋DOC | 02 |
| 3 | File Cache 很多但拿不到：閘門只認 strict free；macOS 刻意把 free 壓低；file cache 主體很可能是 Strata 用 `bytesNoCopy` 包住、由 keep-alive 保持 wired 的模型頁，回收它就是傷 Strata | 推論，NOT_VERIFIED | 02 §3；Strata `mtl_rt.mm` |
| 4 | `iogpu.wired_limit_mb` 只放寬可 wire 上限，不產生 free 頁；不是目前瓶頸，不建議修改 | DOC＋推論 | 02 §2 |
| 5 | **O1／O2 只降低 H3 程序內峰值，不會讓 36.22 門檻變容易通過**；唯一能直接增加 strict free 又不碰 Strata 的方法，是正常結束真正閒置的程序（G3） | SOURCE | 02 §4、03 |
| 6 | 新缺陷：mmh3 硬閘的 strict free 含 speculative（file cache 預讀頁），與動態 veto、Director 的算法不同，比它們樂觀 | **FAIL** | `runtime.swift:535` vs `:859` |
| 7 | O2 對 fused INT8 主 DiT 需額外開 `MMH3_METAL_PACKED_FFN_CHUNK=1` 才生效；若正式配方是 INT8，R2 估的 3.55 GiB 預設拿不到 | **FAIL**（相對預期） | `dit.rs:1409` |
| 8 | G2 只修失敗批次的帳；其他 in-flight 批次的額度仍未對帳 | PARTIAL | `runtime.swift:198–206` |
| 9 | Director 固定 10 分鐘逾時並直接 SIGKILL；有界 DiT 變慢後，全解析度 Pose 可能逾時並讓 fence 卡住 | 風險 NOT_VERIFIED | `native_video_lease.go:252` |

差距：目前 strict free 15.49 GiB，離 36.22 還差 **20.73 GiB**。兩個原始碼已點名的可疑常駐 Metal 程序是埠 7836 的舊版 H3 server 與埠 7859 的 Draw Things gRPC worker，是否在跑、佔多少都 NOT_VERIFIED。

## 3. 交付內容

| 檔案 | 內容 |
|---|---|
| `01-實機記憶體帳本與程序盤點.md` | 連線結果、帳本口徑、待填帳本、盤點分類規則 |
| `02-macOS隱藏限額與Metal結論.md` | Q1–Q6 結論、隱藏限額、File Cache 問題、36.22 組成、口徑不一致 |
| `03-閒置程序安全退出方案.md` | 退出原則、五項閒置判定、候選與預估、實測驗證、巡檢規則 |
| `04-R3原始碼審查.md` | 9 項發現（R3-F1～F9）、O1／O2／O3、租約與同步 |
| `05-R3-G3G4實作規格.md` | 優先順序、每項位置／收益／風險／驗收／回滾 |
| `tools/mac_mem_ledger.sh` | 唯讀帳本：`vm_stat`、sysctl、iogpu、ioreg、Strata `/health` |
| `tools/metal_probe.swift` | 唯讀 Metal 限額探針 |
| `tools/proc_ledger.swift` | 唯讀程序帳本（`proc_pid_rusage`） |
| `tools/proc_inventory.sh` | 唯讀分類（PPID 遞迴保護），不送任何訊號 |

工具驗證：兩個 shell 腳本已通過 `bash -n`，帳本 awk 與分類邏輯已用假資料在 Linux 上測過；兩個 Swift 檔在本環境無法編譯，**編譯 NOT_VERIFIED**。

## 4. R3 G3／G4 修復順序

1. G3-1 實機帳本與盤點（唯讀）
2. G4-1 統一 strict free 口徑（只會更嚴）
3. G3-2 逐一正常結束經同意的閒置程序並實測
4. G4-2 O1 有界 DiT 實跑驗收（峰值 −16.3～−18.5 GiB，SOURCE）
5. G4-3 O2 主 DiT packed 分塊與減少排空（再 −3.5 GiB，SOURCE）
6. G4-4 `work_bytes` 依 tile 計算
7. G4-5 O3 帳本補完（不擴池）
8. G4-6 Director 逾時改 SIGTERM＋收據
9. G4-7 峰值證據包，供使用者決定 `--vram-budget`

## 5. 需要使用者決定

| 編號 | 決策 |
|---|---|
| D-R3-1 | 讓 Mac Studio 能被連上做唯讀診斷，或由你／Muse 在 Mac 上執行 `tools/` 並回傳摘要 |
| D-R3-2 | 確認保護清單（Strata、Director、RDC、Parsec、Tailscale、Hermes Gateway、ChatGPT 之外是否還有） |
| D-R3-3 | 盤點後，逐一同意哪些閒置程序可以正常結束（尤其 7836、7859） |
| D-R3-4 | 是否允許用 `sudo powermetrics` 讀每程序 GPU 活動（唯讀，但需要 sudo） |
| D-R3-5 | G4-2／G4-3 實跑的授權時段 |
| D-R3-6 | 確認正式 Pose 配方的 `--linear-precision`（決定 O2 要不要開 packed 開關） |
| D-R3-7 | G4-7 證據出來後，是否另案重審 `--vram-budget`（等同調整門檻值；本輪不做） |
