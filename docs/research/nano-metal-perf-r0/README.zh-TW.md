# Strata Nano Metal Performance Audit R0（研究分支）

日期 2026-12-24。審查對象：`research/nano-r1-weight-zero-copy-20261224 @ f32a0c8`，引擎原始碼與現役核心 `96634f1`（NC_MAP_RO=1）逐位元相同（`git diff 96634f1 f32a0c8 -- engine` 為空）。上游 `Niko1221/Strata` main 仍是 `b931c306`，本地 Nano 即以此為基底。

**性質：R0 只做原始碼審查、理論帳本與實測設計。沒有在 Mac 上執行任何東西，沒有載入模型、沒有占用 GPU、沒有動 8080 與 main。** 所有「預估」都是模型推算，不是實測；「實測」只引用倉庫內既有證據檔或使用者 2026-12-24 的回報，並註明出處。

## 一句話結論

Vision 慢的主因已在原始碼中確定：**注意力的 softmax 在 CPU 上單執行緒算（每張圖 30 層 × 16 頭 × N² 次 `exp`），而且每一小塊矩陣乘法都單獨送一個 command buffer 再同步等待（每張圖 1.3 萬～4.7 萬次）**；兩個孤立量測點（448²、1024²）都能用這兩項加上 CPU 權重展開解釋到 ±0.4 秒內，560×700 的 114 秒則比同模型的 10.5 秒多出約 104 秒，最符合「上萬次同步小 CB 排在其他三槽文字解碼後面等」的推論。修正不需改精度、不需新權重，屬於「Zero-copy 等級」的高收益低成本項目。

文字解碼方面，靜態帳本顯示每 token 讀約 5.33 GB，其中 **Q8_0 主幹佔 86%、LM head 單獨佔 16%、IQ3 專家只佔 13%**；實測 81.12 tok/s 對應有效頻寬約 433 GB/s，已接近記憶體上限。在不改權重的前提下，最大的槓桿是讓更多 row 共用一次主幹讀取（DMTP verify、四槽合批），以及消除每回合 CPU 編碼與同步的空轉。

## R2～R5 階段結果（2026-12-24 追加，全部為原始碼、模型或 CPU 原型，未實機）

- **R2 Vision**（`10_R2_VISION_GPU`）：全 GPU FP32 資料流每張圖約 31 次同步；模型 448² 約 0.26 s、1024² 約 1.8 s。
- **R3 跨槽合批**（`11_R3_MULTISLOT_BATCH`）：四路總量模型約 231～254 tok/s（今天約 108）；新發現 R3-F1（B2 arena 仍假設 fp16 KV，四槽多配約 5.7 GiB）、R3-F2（`SmallExpGroup.q[4]` 擴 T 時會靜默丟專家輸出）。
- **R4 溫度取樣**（`12_R4_DMTP_SAMPLING`）：TDSM 讓溫度取樣也能用 DMTP 且分布精確；GPU 候選取樣原型 960/960 與現行取樣器逐位元相同；新發現 R4-F1（上游取樣器分布定義與 Metal 不同，不能直接搬）。
- **R5 Roofline**（`13_R5_ROOFLINE_UPR`）：M5 Max 單流受頻寬限制，多路上限在合批；M5 Ultra 單流約 106～149 tok/s（假設）；新發現 R5-F1（prefill indexer 分數可逐位元無損地降讀取量）；R0～R5 全項排名與 U-PR-1～3 詳細。

## 依效益 × 可信度 × 成本排序（完整欄位見 `07_ISSUES.zh-TW.md`）

| 序 | ID | 問題（檔案:行） | 狀態 | 預估效益 | 修改成本 | 精度 |
|---|---|---|---|---|---|---|
| 1 | V1 | Vision 注意力 softmax 在 CPU、每 128 query tile 兩次同步 MPS（`nc_pixtral_forward.mm:39-69`） | 已確認缺陷 | 1024²：48.2 s → 估 6～9 s | 小（約 80 行） | 維持 FP32，僅 ulp 級差 |
| 2 | V2 | Vision 共享租約持有到整段文字 prefill 結束才放（`nc_engine.mm:4171`→`4296`） | 已確認缺陷 | 其他圖片請求不再被長 prefill 擋住 | 極小（移動 1 行） | 無 |
| 3 | V3 | Vision 每個 linear 逐 tile pread＋CPU BF16→F32＋同步等待（`nc_pixtral_linear.mm:38-69`） | 已確認缺陷 | 每張圖省 1.65×10⁹ 次展開、5,360 次同步（孤立約 2 s，競爭下更多） | 小～中 | 無（BF16→F32 是精確轉換） |
| 4 | S1 | DMTP 每回合整個 command buffer 編碼完才送、再 `waitUntilCompleted`，GPU 在 CPU 編碼約 425 個 dispatch 時空轉（`nc_engine.mm:3355-3364`、`3437-3456`） | 原始碼確認＋效益待實測 | 若回收 0.8 ms/回合：107.7 → 約 114 tok/s | 小 | 無（同 kernel 同順序） |
| 5 | V4 | Vision 其餘逐元素運算（SiLU、RMSNorm、2D RoPE、殘差、merger、GELU）全在 CPU 單執行緒（`nc_pixtral_forward.mm:119-151`） | 已確認缺陷 | 每張圖省 0.2～1.0×10⁹ 次 `exp` 與大量 memcpy | 中（可移植 `ds4_vision.metal`） | 維持 FP32 |
| 6 | S2 | 取樣請求（temperature>0）不走 DMTP、不 pipeline，CPU 每 token 對 262,144 logits 配置與 partial_sort（`nc_engine.mm:3965-4008`、`4430-4446`、`4234`） | 已確認缺陷 | 取樣請求估 +15～40%；再加無損 DMTP 可更多 | 中 | 無損（同 RNG 序列） |
| 7 | S3 | DMTP 草稿詞表只有頻率前 16,384＋512 動態列，詞表外的目標 token 永遠無法被草稿命中（`nc_engine.mm:2664-2669`、`2856-2873`） | 原始碼支持的假設 | α 0.577→0.65～0.70 時 112～116 tok/s（模型） | 小 | 輸出不變（verify 精確） |
| 8 | D1 | 長上下文解碼：indexer 每 token 讀全部 ikc，top-2048 只用 1 個 threadgroup 做 4 輪 radix＋非合併讀的壓縮（`nc_kernels.metal:1364-1485`） | 原始碼確認＋效益待實測 | 256K 時 bytes +11%，另估 1～2 ms/token 單核延遲 | 中 | 位元相同（同選取集合與順序） |
| 9 | M1 | 四槽完全不合批：每槽各讀一次 4.58 GB 主幹，四路總吞吐 108.0 ≈ 單路 107.7（`docs/research/nano-metal-memory-r1/FINAL-RESULT` 第 11-14 行） | 已確認（實測＋原始碼） | 模型上限約 2.5～2.8 倍總吞吐 | 高（架構變更） | 需逐列不變性驗證 |
| 10 | P1 | Prefill indexer 純量 FP32 打分＋6 輪讀 256 MiB SCORES，256K 時超線性多出 44.5 s（`nc_engine.mm:1739-1772`） | 原始碼支持的假設 | 256K TTFT 估 −15～30 s | 中 | 打分換矩陣單元需閘門 |

其餘項目（GPU keep-alive、子槽 residency set、GDP 歷史回滾、dispatch 融合、TMAX、DMTP k 值、記憶體）見 `07_ISSUES.zh-TW.md`。

## 文件

| 檔案 | 內容 |
|---|---|
| `01_VISION.zh-TW.md` | Vision 完整路徑、逐步 CPU/GPU/同步帳本、三個實測點的擬合、修正方案與 A/B |
| `02_DECODE_LEDGER.zh-TW.md` | 每 token 運算／頻寬／kernel 調用／同步／暫存配置五本帳 |
| `03_PREFILL_LONGCTX.zh-TW.md` | Prefill、DSA indexer、Q4 KV、TMAX 與長上下文 |
| `04_DMTP5.zh-TW.md` | Draft/Verify 成本模型、接受率、k 值、回滾、取樣請求、單路 >100 tok/s 配置 |
| `05_MULTISLOT_SYNC_MEMORY.zh-TW.md` | 四路並行、command queue、residency、keep-alive、實體記憶體與 H3 共存 |
| `06_UPSTREAM_QWEN4_APPLE.zh-TW.md` | 與上游 CUDA、Qwen4 Metal、DS4 Vision 的逐項比較與可直接移植技術 |
| `07_ISSUES.zh-TW.md` | 問題清單：檔案、行號、證據、根因、觸發條件、效益、修改、風險、A/B |
| `08_ROADMAP_AB.zh-TW.md` | R1～R6 路線、每項實機 A/B 驗收步驟與使用者閘門 |
| `09_SOURCE_EVIDENCE.zh-TW.md` | 關鍵問題的原始碼原文摘錄（含行號） |
| `10_R2_VISION_GPU.zh-TW.md` | R2：Vision 全 GPU 資料流、注意力設計、同步與延遲模型、Vision／prefill 與文字解碼的公平排程 |
| `tools/nano_vision_model.py` | R2 Vision 延遲模型（理論）；輸出 `vision_model_output.txt` |
| `11_R3_MULTISLOT_BATCH.zh-TW.md` | R3：四槽共用主幹讀取的跨槽合批、逐 kernel 可行性、指標表、排程、DMTP 整合、新發現 R3-F1/F2 |
| `tools/nano_multislot_model.py` | R3 合批頻寬／算力模型（理論）；輸出 `multislot_model_output.txt` |
| `proto/nc_xslot_batch.hpp`、`proto/test_nc_xslot_batch.cpp` | R3 隔離原型：每槽指標表、整窗輪轉規劃器、專家分組溢位檢查；輸出 `proto_test_output.txt` |
| `12_R4_DMTP_SAMPLING.zh-TW.md` | R4：溫度取樣下的 TDSM 推測解碼、拒絕取樣、逐位元相同的 GPU 候選取樣、CPU/GPU 管線、新發現 R4-F1/F2 |
| `tools/nano_sampling_model.py` | R4 取樣解碼時間模型（理論）；輸出 `sampling_model_output.txt` |
| `proto/nc_sample_exact.hpp`、`proto/test_nc_sample_exact.cpp` | R4 隔離原型：GPU 篩選＋主機精確取樣、TDSM 與拒絕取樣驗證；輸出 `proto_sample_test_output.txt` |
| `13_R5_ROOFLINE_UPR.zh-TW.md` | R5：M5 Max／Ultra 全引擎 Roofline、瓶頸總表、R0～R5 全項排名、U-PR-1～3 詳細、新發現 R5-F1 |
| `tools/nano_roofline.py` | R5 Roofline 模型（理論）；輸出 `roofline_output.txt` |
| `tools/nano_perf_ledger.py` | 靜態帳本計算器（`--check` 對實測錨點）；輸出存於 `ledger_output.txt` |

## 分類規則

- **已確認缺陷**：原始碼本身就能證明行為（例如 CPU softmax、逐 tile 同步、租約範圍），不靠推算。
- **原始碼支持的假設**：行為已確認，但對速度的影響要實機量。
- **待實測**：需要 Mac 上的計數器或 A/B 才能判斷。
- 帳本中「有效頻寬 433 GB/s」是「模型位元組數 ÷ 實測時間」，不是硬體計數器；M5 Max 的峰值頻寬本環境無法查證，列為 R1 第一步實測（見 08）。

## 限制

- 本環境沒有 Mac、沒有 Metal，沒有任何 build 或 GPU 執行；GitHub Issues/PR 網頁讀不到，上游調研以 git 歷史與原始碼為準；未連 Hugging Face，未讀取 GGUF 實際張量型別，主幹 Q8_0 是由 5.07 GiB 實測大小反推（誤差 0.006 GiB），R1 第一步用 header-only 統計確認。
- Apple Metal 官方文件頁面本環境未抓取；文中提到的 API（`MPSMatrixSoftMax`、`MTLResidencySet`、`MTLIndirectCommandBuffer`、Metal 4 tensor ops）以倉庫內既有使用與公開 SDK 名稱為準，R1 實作時需以 Xcode SDK 標頭再核對。
