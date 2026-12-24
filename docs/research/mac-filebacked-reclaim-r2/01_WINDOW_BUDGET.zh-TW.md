# Reclaim R2：逐窗口預算（研究候選）

基準 3066cd015288d66ca5580bb559300cd354543b1d；不部署、不合併 main。

## 實際問題
2026-12-24 正式回收請求 8 GiB，兩檔觀察到 37.81 GiB 檔案駐留減少，整機 strict free 0.99→38.79 GiB。原因：原生程式在檔案之間檢查預算，整檔可能遠大於剩餘預算。整機變化不是逐檔因果證據。

## 最小修改
以頁面對齊的請求範圍扣除預算；每次最多 1 GiB，剩餘不足一頁即停止。每窗口重新檢查壓力、swapout、時限、檔案身分及髒頁；原有程序掃描在長檔案內按時限或範圍刷新。保留既有權限及受保護路徑。HTTP 保留原預算精確度、原生 header 參與編譯快取雜湊。回執區分 requested_bytes、mincore 觀察及 strict free delta；舊回執缺證據明列 NOT_VERIFIED，不將回收範圍冒充物理可用量。

## 驗收
- Mac arm64 clang GNU11 -Wall -Wextra -Werror 編譯：PASS。
- 原生 4 KiB/16 KiB 頁面、尾端不足整頁、預算不足一頁及 40.6 GB 檔案／8 GiB 預算算術：PASS。
- Mac 實機隔離 16 MiB 新建測試檔（不接受外部路徑）：回收前駐留 16777216 B、髒頁 0。請求 4194304 B，觀察窗口駐留減少 4194304 B，測後全檔駐留 12582912 B，BUDGET_REACHED。逐 byte 及 inode、size、mtime 不變，PASS；原檔保留。此測試直接驗證候選原生窗口函式，非正式服務端到端。
- 既有 20 項 Python 控制器回歸：19 本機 fake + 1 隔離 loopback HTTP route PASS；額外 7 種回執斷言 PASS（20 本機 fake 加 1 HTTP，共 21 測試）。
- 尚未驗真實多 GiB 正式回收、實際工作負載壓力突變及新版引擎整合。原有程序掃描可見性與 OS 非同步回收限制不因本修復消失。不承諾整機 Free 的嚴格上限或等同請求量。

重現：在獨立測試目錄，以 clang 編譯 fbr/test_fbr_window.c 和 fbr/test_fbr_fixture.c；後者僅在壓力正常、機器安全時執行，建立並保留自己的 16 MiB fixture，無現役模型、程序操作或全系統快取清除。正式使用仍需獨立審核和受控部署，保持舊 8080/Qwen4 服務。

隔離試驗前後：四個 262144 context 槽位均可讀且 idle、memory pressure=1，累計 swapouts=135245297 不變，swap used=10096.56 MiB 不變；全局 free 變化不歸因於 4 MiB 試驗。未發送 LLM 推理、無服務重啟。
