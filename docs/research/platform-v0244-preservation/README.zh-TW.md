# Strata v0.2.44 隔離平台保全

原始上游 464a7bde8c67caf98a65a971fa8bc9856720941c（官方 v0.2.44 / 全局 Engine 0.1.96）。
隔離原生源碼 c3d6be884e0e375256fcfba18bf86b74ad0e6cdc：現役 64056e7 工作樹五項 Qwen4 W64/KQP/MTP patches 原封保留；這五項上游基準 blob 無變動。完整 patch SHA256 8cee7b4c1778693c70578b1f9164f1d54b9d755d140ed2ac8e8dd5ee27d76643。

隔離平台候選 da61b3ba86cb1518de46e91e921d69dea87f343f：僅採現役已提交的 2f6efd48becc5fd922c287c65360b32587cc36a0 客製 app/terminal 差異（共同祖先 b931c30634583e5db46bb8ef95433b13d588c249）；38 paths，37 原封 blob，server.py 一處乾淨三方整合。原先額外 staged changes 並未採用或改動。
server.py SHA256 e2be0e810a01976f7bf851a1a1985e364e06f7bfa0b20cb09dce9b9fd1bbbe16。自有 Monitor 帳本、Census、Reclaim、H3 admission、受控回收與測試保留；上游新功能及錯誤訊息映射保留。

## 實際證據
- 25 個選定 Python 檔案 AST 與 JS syntax：PASS。
- 純離線 mac_memory_admission / mac_memory_ledger / nano_weight_receipt：19/19 PASS。
- 模擬 DOM Monitor/Census/Reclaim：15/15 PASS。
- git diff --cached --check：PASS。
- 平台原始碼路徑暨 blob 保全清單見 TSV。
- 現役 Qwen4 原工作樹與 8080 wrapper 保持不變。外部 Director 與准入配置不屬於本次源碼替換，正式部署應保持原有受管安全機制，不能以 source-only 宣告實機安全通過。
- 本記錄未執行模型或開啟服務，未回收記憶體；正式平台端到端驗收 NOT_VERIFIED。其他隔離引擎實測另有獨立證據，不能算作本平台端到端驗收。
