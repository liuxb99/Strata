# H3 OS available 准入候選（2026-12-25）

使用者要求不再使用 36.22 GiB strict-free，讓 OS 按需回收 inactive，並納入 Swap 上限。
以唯讀凍結的 MAC-COEXIST-v1 C124-stage-memory.csv（20 個 stage、1344×768×124，H3 lifetime peak 19.674702 GiB，pressure 全 1，swapout 全 132566219）為保守依據；C124 原生記錄 reserve 8589934592 B。正式初始估算 ceil(19.674702+8)=28 GiB OS available。22 幀雙人峰值 7.602482GiB，尚不把單獨的短片估算套用所有輸入。此歷史基準是 Qwen4 常駐、非 Nano MXFP4 四路滿載的 H3 端到端驗收。

- Monitor 同一 vm_stat 的 OS available = Free+Inactive+Speculative；H3 需要 28 GiB，Swap 上限初值 8 GiB（可用既有私有 protect.json admission.maxSwapUsedBytes 調整），Swap 餘裕獨立列，不當作 RAM。壓力非正常、Swap 達上限或資料缺失 fail closed。
- Admission API、Monitor、Reclaim 預算統一採用該政策；可用達標，不為抬高 Free 觸發 H3 回收預算。不重加可能已在 inactive 的 file-backed/candidate，不加估計壓縮或 Swap。可用不足時只能以已登記安全 Reclaim 候選做受控動作、重新實測後再判斷。
- Native fbr VM JSON 新增 swap_usage_ok，避免 sysctl 失敗冒充零 Swap。歷史 strict-free R5 路徑仍可顯式配置以保持舊回歸，但不是新預設。上方 Monitor 與 API 從同一既有本機政策讀取。
- Mac 實機候選 native fbr_procs 唯讀測量 OS available 37150654464 B = 34.598 GiB，Swap 4703059968 B ≈4.380 GiB，上限 8 GiB，余量約3.62 GiB，pressure 1，capacity verdict READY_NOW，reclaimBudget 0。此僅容量估計，nativeAdmissionStatus NOT_VERIFIED。
- Python 原有 R2/R5、fixture、API 與新准入回歸已通過 75/75（另新增一個同政策測試單跑通過），Node 15/15，原生 fbr_procs/census/evict clang -Werror 編譯 PASS。舊 receipt 測試使用明確的歷史配置，未改裁決標準。
- Director 已實際確認舊安裝的專用 director-run 二進位 vcs.revision 2f0943564729a6d306f51389c819df1dc5176484，operator launcher 也仍有 2373718 strict-free 硬閘。不能僅以本版 Monitor 容量 ready 聲稱整條啟動已可用。原生監督的實際壓力、Swapout、GPU 分配、受保護服務及任務控制不放寬；Nano+H3 實片仍需驗收。

本次候選未部署，main 未動。
