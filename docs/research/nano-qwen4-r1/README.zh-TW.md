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

## 七個問題的結論

**1. 哪個模型較強？**
Nano。公開證據一致：AA Intelligence Index 35.6 對 24.7、Terminal-Bench 32.8 對 21.2、capy-flash 私有 agentic 題 0.56 對 0.32（成對差 +0.24，信賴區間 +0.09～+0.40）。現役量化的保真度也差很多：Nano 4-bit 約 KLD 0.0016、Top-1 98.3%；Qwen4 UD-IQ4_XS 約 0.0532、91.8%。限制：兩者都沒有公開的中文長篇評測。

**2. 哪個較適合 Hermes 長時間自主工作？**
程式、工具呼叫與 agent 任務選 Nano。中文長篇創作兩者都沒有證據支持，且都有循環回報；Qwen4 有官方的 presence_penalty 可用，Nano 依官方不可用 penalty。建議 Nano 先完成 P0-2、P0-3 與 P1-4 的分篇策略再擔任長篇創作。

**3. Nano 最可能的根因？**
主要是模型原生：自我強化的重複機率，加上「分 10 篇、對仗工整」這種要求結構重複的任務，以及 DSA top-2048 檢索回饋與 GDP 有限狀態，使格式成為吸引子。Strata 端有一個確定的放大因子（無 seed 時固定 42，跨請求共用亂數序列），和一個可能更大的條件式因子（設定缺 `arch` 時改用 Qwen 的 top_p 0.95／top_k 20，現役是否觸發未確認）。**不是** KV 精度、不是 4×256K、不是 DMTP。

**4. Strata 與官方實作的實質差異？**
(1) 接受非官方的 `reasoning_effort: none`；(2) 無 seed 時固定 42；(3) 缺 `arch` 時採樣卡錯誤，且啟動訊息不反映實際值；(4) 取樣只看前 2048 名；(5) KV 為 Q8_0（比官方 FP8 精確），indexer FP16（官方 FP8）；(6) DMTP 延伸到 5（只影響 greedy 速度）；(7) lm_head Q8_0（官方 BF16）；(8) GDP 卷積輸出保持 FP32（官方 BF16）。MoE 路由、Wide residual、GDP、DSA 的數學逐項一致。

**5. 可由原始碼修正的？**
P0-2（arch 缺省）、P0-3（隨機 seed）、P1-1（none 對應 low）、P2-1（候選上限）、P2-2（除錯開關防呆）、P2-4（Qwen4 取樣順序選項），以及可選的 P2-5 DRY 類抑制。全部不改權重、不動記憶體配置。

**6. 屬於模型限制的？**
自我強化重複、DSA 稀疏檢索回饋、GDP 有限狀態記不住細節、對 top_p 截斷敏感、官方禁止重複懲罰。中文長篇創作很可能是 Nano 的弱項之一，但幅度須 P1-3 的官方同題對照才能量化。

**7. 如何在保持 4×256K 下恢復原生品質？**
保留 Q8_0 KV（已在 85 GiB 上限內）；修 P0-2、P0-3、P1-1；Hermes 不送 temperature 0、不送 none、不加 top_p；以 P1-2 對官方 vLLM 做 KLD 驗收；長篇改為大綱 + 分篇生成並帶禁用清單。以上都不改權重、不減槽、不降 context。

## 證據分類

| 類別 | 項目 |
|---|---|
| 原始碼已證實的缺陷 | F-S1 arch 缺省改用 Qwen 卡（觸發未確認）、F-S2 固定 seed 42、`none` 非官方模式、`NC_FIXEXP` 可在 serve 生效、Qwen4 Metal 取樣順序 |
| 數學 / 靜態模型 | Q8_0 KV 誤差約為官方 FP8 的 1/5；固定 seed 使同名次選擇機率 5.3% → 25.5%；GDP 有限狀態 |
| 高信心推測 | 主因為模型原生的自我強化 + 結構重複任務；DSA 檢索回饋；中文長篇為 Nano 弱項 |
| 未確認 | 現役設定的 `arch`、Hermes 實際送出的參數、是否分篇請求、2048 候選截斷的實際質量、Strata 對官方 vLLM 的 KLD |

## 與 R0 的關係

R0（`research/nano-longgen-quality-r0-20261225` @ `f7d126b`）建好了對照驗收工具與測試矩陣，但以 `a8446f2` 為底。本輪確認現役是 `f18d756`；R0 工具仍可用，執行時以 `f18d756` 的二進位為準。R0 的實機項目（E0–E9）仍待 小豆／Hermes 執行。
