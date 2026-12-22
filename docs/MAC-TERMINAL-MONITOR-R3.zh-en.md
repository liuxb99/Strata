# Strata R3 — 現役終端 Monitor / Existing terminal Monitor

## 正式範圍

沿用 Strata 既有 `/#monitor`、`/metrics` 和終端網站，不啟動另一套桌面 App 或服務。Darwin 的可選 `memory_ledger=1` 只回傳整機聚合資料：不重疊的實體記憶體帳本、file-backed、swap、pressure、strict free 與既有 36.22 GiB 數字門檻；實際 H3 准入始終獨立標為 NOT_VERIFIED。File-backed 暫全列未分類；額外保證容量為零、實際可回收量未知。程序身分、逐程序 footprint、Director 授權、回收執行及 Metal 回收證明尚未驗證，操作按鈕停用。不加入任何任意程序終止、shell、purge 或新的服務入口。

## Mac 實機驗收 / Physical Mac acceptance

- 2026-12-22 15:30:24–15:30:43 UTC+08:00，經操作人授權的 UI-only graceful replacement；保留原引擎、模型、INT8 KV 的既有配置及四槽各 256K。原四張檔案前置 SHA 與既有主線一致，完整備份後只更新五個終端前後端檔案。HTTP 200、四槽讀回正常；Swap 422.56 MiB、Swapout 零增量，壓力等級 1。停止前有執行中工作，經明確授權中斷。切換紀錄 SHA-256 `dc124894085ceefb74bd3ae4b686f38e9e16ea64c7fb07b3db158e1a98932c1e`。
- 新資料路由原生量測時：128 GiB 守恆，strict free 50.193 GiB、wired 38.595、anonymous 19.083、compressed 1.454、file-backed 17.884、other 0.792；未執行記憶體清理或 H3。這些為同一採樣時間點的實測，不是可分配容量預測。
- 實際瀏覽器驗收發現 renderer 呼叫不存在的 `text`；新增 executable regression 在舊程式 RED，修正 `textContent` 後 GREEN；靜態檔原子替換未再重啟 8080。15:33:30 現役頁顯示 128.00 GiB、strict free 43.29 GiB、file-backed 18.26 GiB、36.22 GiB Pass / Actual admission Not verified、Guaranteed additional 0、Director disabled。正式候選 `bc555e1bed03bd6fb64b36bbe20ec9025110f989` 的五個終端部署檔逐位元核對與現役檔一致。
- Mac 聚焦驗收：原生帳本測試 5/5、實際既有隔離 HTTP 路由 fixture 1/1（正常和 opt-in、無資料、無程序資訊）、終端 UI 4/4，加上既有法文排版 2/2；實際終端頁已運作。正式完整 CI `50999950708` 的既有 fake-engine smoke 已通過；截至本報告完整 server suite 尚未結束。另一個未納入此提交的 host UI 研究候選完整測試未結束，五個已觀測失敗中四個基線也失敗，一個屬於被排除的 host 法文翻譯變更。此主線範圍不包含任何 host UI 產品檔變動。全套產品回歸尚 NOT_VERIFIED，不宣稱全套 PASS。

## Rollback and limits

The existing terminal page and service are reused. The optional aggregate ledger is observational and does not grant admission. No process termination tool, private process list, arbitrary shell or reclaim control is enabled. Exact pre-update server and static assets plus the original unchanged launch configuration were backed up; restore those four prior assets on an authorized controlled service replacement and leave the optional new module inert if unused. The original engine executable and launch configuration were not replaced. The initial browser render defect was fixed by a static-only update, with an executable regression. Focused Mac tests and actual live UI passed; the broad product suite and Director-mediated reclaim, physical release evidence and H3 video remain NOT_VERIFIED. No other service was stopped for this change.
