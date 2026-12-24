# Strata Metal 統一權重載入規範（R1 已驗成果與后續審查）

Nano R1 實機：同配置 59.08 GiB，改成原始權重只讀共享映射後 Free 增37.48 GiB，GGUF/DMTP dirty歸零，原始檔mincore駐留量相同。不得把此容量假設套到所有後端。Qwen4 已有正確 RO/MAP_SHARED 路徑；待逐一審核其他權重及 arena，再做最小改動。Glimmer 等後端的raw matrix複製是不同問題。保留量化布局、編碼／解碼、四槽、DMTP、Vision、各後端既有安全門檻。

## 共用不可變權重視圖
- 定義明確 backing 類型：`FILE_DIRECT`（原始檔只讀共享映射／GPU讀）、`ANON_ADOPT`（已有匿名權重 backing 的單次adopt）、`TRANSFORM_OWNED`（確實需要轉碼或重排）、`STREAMED_CACHE`（實際按需頁或arena）、`UNKNOWN`（未能證明物理歸屬）。禁止把所有 buffer 一律標成 zero-copy。
- 可直接使用且布局、offset、對齊及分片符合同 kernel ABI 的 immutable file tensor：優先 O_RDONLY + PROT_READ/MAP_SHARED；Metal NoCopy view，不允許GPU寫入，檔案生命週期、頁對齊、maxBufferLength、GPU fence、buffer ownership與alias有明確持有者，不提前unmap。確實需要寫入/轉碼者保持獨立有限的可寫backing，記錄來源與用途，禁止改動原始權重。
- tied weight 優先共享同一不可變視圖；相同物理backing不同view不重複計帳。複製若為性能必要，必須記錄有證據的A/B收益及實體代價。串流模型不得為展示zero-copy而全量常駐。
- 防退化：對固定 A/B 設定保留原始檔SHA/檔案駐留、GPU NoCopy讀fixture、實際command完成、GPU輸出數值、真模型輸出及長上下文、多槽、電影共存、OS壓力及Swap；原檔hash不因測試改變。拒絕任何寫入immutable mapping或來源不符情況，不繞過資源閘門。
- Monitor 必須分開：系統物理128GiB分類守恆、Metal allocated at READY（配置容量）、mapped virtual bytes（虛擬空間）、原始檔cache residency、映射dirty/COW、實際private footprint。後四者視圖可能重疊，不可相加。單看map flags、MTL長度或file-backed減少均不能認定已釋放實體；只有原檔resident未降、dirty下降及完整物理對帳一致才稱實體節省。對live physical/dup尚未逐頁驗證者明列NOT_VERIFIED，不能填0。不可把程序身分、PID或私密路徑經遠端API公開。

## 給 Claude 的下一輪審查
先讀 R1 physical-ab.json 和 R0帳本，再核對各原生引擎具體 source SHA；Qwen4唯讀主檔已正確，不從Nano重複移植。對真實重複副本列出根因、最小修復、必要轉換與先後依賴。優先從 Glimmer raw tensor／tied output 等有具體來源複製證據處著手。只在維護窗隔離試驗同一模型/配方；不混入 workspace/KV等R2–R5改動，保留回滾與既有功能。給獨立審查明確 PASS/FAIL/NOT_VERIFIED。未實測的容量只列上限，不承諾節省。

Monitor R1 候選在 native READY capture event 只輸出 numeric allocation/mapped mode/bytes，physical ownership 仍需外部實機量測。隔離HTTP授權、帳目與Reclaim測試30/30 PASS，實機新版Monitor部署仍待獨立確認。
