# 06 帳本與介面的 Free 對帳（2026-12-25 補）

起因：你指出本報告帳本的 Free 與介面顯示對不上。介面裡有四個看起來都叫「free」的數字，算法不同；帳本只用其中一個。另外帳本有一個假設已被同日的 Census v2 實機部署推翻，這裡一併更正。

## A. 介面上的四種「free」（`cb34bcf`，現役 8080 前端）

| 介面位置 | 顯示 | 算法 | 程式位置 |
|---|---|---|---|
| Monitor「記憶體帳本」 | Strict physical free | vm_stat `Pages free`（不含 speculative、purgeable、inactive） | `server_parts/mac_memory_ledger.py` 43；`web/app.js` 893；`web/index.html` 189 |
| H3 准入一行 | free now | strict free + speculative（預讀）+ purgeable | `server_parts/mac_memory_admission.py` 72；`web/app.js` 1014 |
| System RAM 卡 | used / total（隱含 free = total − used） | psutil `virtual_memory()`：used = total − available；macOS 上 available = free（含 speculative）+ inactive | `serve/telemetry.py` 2206–2207；`web/app.js` 1285 |
| Census「File cache by owner」 | 各類檔案快取的常駐量 | mincore 逐檔；Metal 釘住的頁計入 Wired，不在 File-backed | `server_parts/memory_census.py`；`web/app.js` 1068 的說明 |

所以同一時刻：System RAM 卡隱含的 free ≥ 准入的 free now ≥ 帳本的 strict free。差額是 inactive 與 speculative／purgeable 頁，通常是數 GiB 到數十 GiB。**本報告帳本裡的 Free 指 strict free**（36.69 → 0.83 → 7.28），只能與 Monitor 帳本的「Strict physical free」比，不能與 System RAM 卡或 free now 比。

## B. 更正：Metal 駐留的模型頁會在 File-backed 與 Wired 之間移動

01 §D 寫「wired 只有 4.59 GiB，所以 no-copy 檔案頁沒有整批計為 wired」。這個推論**不成立**：
- 同日 Census v2 實機部署（`research/filebacked-r2-census-mac-deploy-20261225 @cc63f63`）在 8080 重啟期間每秒取樣：File-backed 16.11–66.47 GiB、Wired 4.66–70.54 GiB，判定為分類轉換（約 58.77 GB），不是釋放。
- File-backed／Census R2 研究（`@30fd423`）指出 XNU 只把可分頁的檔案頁計入 File-backed；GPU 釘住期間這些頁改計 Wired。

影響：
1. **strict free 不受分類轉換影響**（空頁就是空頁），所以 §B 的「Free 下降 35.86 GiB、其中約 17 GiB 不在 8080」這個結論仍成立——它是用 strict free 與「8080 映射最多佔整份檔」的上界推得。
2. **但「File-backed +28.84」這一項的拆法只在兩個樣本都處於同一分類狀態時才可比。** 兩個樣本的 Wired 都只有約 4 GiB，表示當時模型頁都算在 File-backed；之後若介面顯示 Wired 數十 GiB、File-backed 很小，就是同一批頁換了類別，不能拿來對帳本的 File-backed 欄。
3. 對帳時請用不變量：**strict free + wired + anonymous + compressed + file-backed + other = total**（`mac_memory_ledger.py` 的 `complete` 檢查），以及 **file-backed + wired 的合計**，不要單看 File-backed 或 Wired。

## C. 帳本數字已經過時的部分

本報告的實機數字來自 `232fbce47`。之後 8080 已改跑 `95f497ab`（S1 精確專家映射＋S2 受控來源頁釋放，`research/nano-mxfp4-s1s2-20261225`），P1、P4 也各有實機驗收分支。所以現在的介面 Free 理應比帳本表中的 MXFP4 樣本高（S1+S2 推估 +2.67～+5.09 GiB），不會等於帳本裡的 0.83 或 7.28。

## D. 怎麼一次對齊

在同一秒取下列數字（Monitor 帳本面板都有）：strict free、wired、anonymous、compressed、file-backed、other、total，加上當時 8080 的 commit。把它們填進 `mxfp4_mem_ledger.py` 的 MX1（或新增一列），`--check` 會檢查六項加總等於 total；與帳本的差異就能定位到哪一類。
