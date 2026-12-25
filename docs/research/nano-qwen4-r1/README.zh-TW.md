# Qwen4 vs Nano 模型能力及 Strata 推理品質深度調研 R1

日期：2026-12-25。範圍：公開資料、原始碼審查、數學推導、靜態分析。**沒有執行模型推理、沒有跑 benchmark、沒有下載或修改權重、沒有修改引擎或 serve、沒有重啟服務、沒有碰 8080。** 四路 256K 不變。本分支只新增 `docs/research/nano-qwen4-r1/`。

本分支以現役 Nano 引擎 `research/nano-metal-kv-q8-20261225` @ `f18d756` 為底（依其 README 的 17:47 部署回執），對其他程式碼零差異。

## 檔案

| 檔案 | 內容 |
|---|---|
| `01_PUBLIC_RESEARCH.md` | Part 1 公開資料：架構、訓練、能力、中文、長篇循環報告、量化保真度、來源 |
| `02_SOURCE_AUDIT.md` | Part 2 逐函數審查：9 個面向 + Qwen4 路徑，每項附 SHA、路徑、行號、程式碼、影響 |
| `03_ROOT_CAUSE.md` | Part 3 根因數學與邏輯 |
| `04_ISSUES_ROADMAP.md` | P0–P3 清單、修法、迴歸測試、路線圖 |
| `05_REVIEW.md` | 獨立 reviewer 重審結果與處理 |
| `tools/kv_err.py`、`tools/seed_corr.py` | 靜態數值模型（不用權重） |
| `evidence/` | 上述工具輸出 |

## 七個問題的結論（已依獨立 reviewer 意見修訂）

**1. 哪個模型較強？**
整體是 Nano。AA Intelligence Index 35.6 對 24.7、Terminal-Bench 32.8 對 21.2、capy-flash 私有 agentic 題 0.56 對 0.32（成對差 +0.24，區間 +0.09～+0.40；但該測 Qwen4 未設 temperature 與 effort，有干擾）。量化保真度：Qwen4 UD-IQ4_XS 的 KLD 0.0532、Top-1 91.8%；Nano 的 4-bit 參考值 0.0016 / 98.3% 是 Unsloth UD-Q4_K_XL，**不是現役 MXFP4_MOE 檔**，Strata 自己的 KLD 尚未量測。兩者都沒有公開的中文長篇評測。

**2. 哪個較適合 Hermes 長時間自主工作？**
程式、工具呼叫與 agent 任務選 Nano。中文長篇創作兩者都沒有證據支持，也都有循環回報；Qwen4 有官方 presence_penalty 可用，Nano 依官方不可用 penalty。Nano 要擔任長篇創作，先完成 P0 與分篇策略（P1-4）。

**3. Nano 最可能的根因？**
**尚未定論。** 依可能性排序：(1) 任務本身要求 10 篇結構相同，加上對所有 LLM 都有的自我強化重複；(2) server／client 配置：缺 `arch` 時誤用 Qwen 採樣卡（現役未確認）、answer_room 提前收尾 thinking、server 自動補回歷史 thinking、Hermes 的參數；(3) 模型原生的中文長篇弱點與架構特性；(4) 未驗證的數值路徑，例如 latent norm 權重可能靜默變成全 1。已排除 DMTP 與 256K 本身；KV 精度與四槽降為次要但未完全排除。

**4. Strata 與官方實作的實質差異？**
(1) 缺 `arch` 時採樣卡錯誤（thinking：top_k 20、top_p 0.95；none：T 0.7、top_p 0.8、top_k 20），啟動訊息不反映實際值；(2) 無 seed 時每個 GEN 固定 42，其他 Strata 引擎都是隨機；(3) server 自動補回 client 丟掉的歷史 thinking；(4) answer_room 在 max_tokens 內強制收尾 thinking 並注入一句英文；(5) 接受未對真實模型核對的 `none` 模式；(6) 取樣只看前 2048 名（只在 p_max < 0.098 時可能截）；(7) latent norm 找不到時靜默用全 1；(8) KV Q8_0、indexer FP16（官方 FP8；選擇集合可能不同）；(9) 停止條件只有 `</s>`；(10) DMTP5 與 Q8_0 lm_head 等次要差異。MoE 路由、Wide residual、GDP（decode 與 prefill）、DSA 的數學逐項一致。

**5. 可由原始碼修正的？**
P0-2（arch 缺省）、P0-3（每個 GEN 隨機 seed）、P0-4（latent norm 缺失時拒絕載入）、P1-5（長篇時的收尾與補回行為）、P2-1（候選上限）、P2-2（除錯開關防呆）、P2-4（Qwen4 取樣順序選項）、P3-5（停止條件）。全部不改權重、不動記憶體配置。

**6. 屬於模型限制的？**
可能的有：自我強化重複、對 top_p 截斷敏感、官方禁止重複懲罰、DSA 稀疏與 GDP 有限狀態。這些在官方 vLLM 也相同，是否就是本案主因要 P1-3 才能判斷。

**7. 如何在保持 4×256K 下恢復原生品質？**
保留 Q8_0 KV（已在 85 GiB 上限內）；先做 P0-1 只讀稽核，再修 P0-2～P0-4；Hermes 不送 temperature 0、不用 none、不加 top_p、給足 max_tokens；以 P1-2 對官方 vLLM 做 KLD 驗收、P1-3 對循環起點做 teacher-forced 對照；長篇改為大綱 + 分篇生成並帶禁用清單。以上都不改權重、不減槽、不降 context。

## 證據分類

| 類別 | 項目 |
|---|---|
| 原始碼已證實的缺陷 | F-S2 固定 seed 42；F-S4 補回歷史 thinking；F-S5 answer_room 收尾；F-S1 arch 缺省（觸發未確認）；F-E1 latent norm 靜默全 1（觸發未確認）；`NC_FIXEXP` 可在 serve 生效；Qwen4 Metal 取樣順序 |
| 數學 / 靜態模型 | i.i.d. 資料上 Q8_0 KV 比 FP8 精確 3–5 倍（有極大通道時不保證）；固定 seed 提高同名次選擇相關（倍數依分布而定）；候選上限只在 p_max < 0.098 時有作用 |
| 推測 | 任務結構與自我強化為主要候選；DSA 檢索回饋；中文長篇為 Nano 弱項 |
| 未確認 | 現役 `arch`、GGUF 張量名、Hermes 參數與 max_tokens、是否分篇、上游 #11118 正文、Strata 對官方 vLLM 的 KLD、四槽執行期隔離 |

## 與 R0 的關係

R0（`research/nano-longgen-quality-r0-20261225` @ `f7d126b`）建好了對照驗收工具與測試矩陣，但以 `a8446f2` 為底。本輪確認現役是 `f18d756`；R0 工具仍可用，執行時以 `f18d756` 的二進位為準。R0 的實機項目（E0–E9）仍待 小豆／Hermes 執行。
