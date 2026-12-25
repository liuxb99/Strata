# 02 官方參考、社群對照方法與社群回報（2026-12-25 查閱）

## A. capy-flash 的 KLD 0.0025／Top-1 98.4% 是怎麼來的
- 出處：capy-flash `docs/reports/agentic-bench.md`（commit `ea332f8`，2026-12-24）：「On the public basalt-quality-v2 reference (Mistral's own vLLM serving, 491k tokens) the same weights and kernels give a mean KLD of 0.0025 and 98.4 % top-1 agreement.」設定：capy-flash v0.18.0、Mistral 原始 MXFP4 路由專家、BF16 activations。
- 方法本身是 **Basalt quality suite**（`jesdga95/basalt` `docs/precision/quality-suite.md`，MIT）：
  - 參考：Mistral 的 vLLM fork（commit `16916ca8…`）、**BF16 activations 與 BF16 KV**、eager、H200，checkpoint revision `9cd610c3…`。
  - 語料：417 段對話（chat／code／reasoning／multilingual／tools／long 8K～31K），687,743 token，其中 **491,059 個 assistant 位置**；assistant 回合是參考模型自己 greedy 寫出（reasoning effort `low`，含 `[THINK]`）。
  - 每個位置存參考的 top-K log-prob（累積 1−1e-6、最多 256）與剩餘質量；受測引擎**以完全相同的 token 序列 teacher-forcing**，算 KL(ref‖test)（top-K＋剩餘桶）、Top-1 一致率、PPL 比；誤差棒以「整段對話」bootstrap。
  - 參考檔：Hugging Face `jesdga/basalt-quality-v2` 的 `mistral5-nano-preview/ref_mistral5_nano_assistant.safetensors`。
- 同一參考下的已知數值（社群自報，非本輪實測）：

| 引擎／設定 | KLD | Top-1 | 來源 |
|---|---:|---:|---|
| capy-flash v0.18.0，BF16 activations | 0.0025 | 98.4% | capy-flash agentic-bench |
| Basalt，MXFP8 trunk、8-bit activations、`--kv fp8` | 0.00601 ± 0.00016 | 97.32% | Basalt precision/mistral5 |
| Basalt smoke 21 段，`--kv int8` | 0.0048 ± 0.0004 | 97.4% | 同上 |
| Basalt 分項 `long`（8K～31K） | 0.0100 | — | 同上 |

這兩個數字定出「實作正確的引擎」大約落在 KLD 0.0025～0.006、Top-1 97.3～98.4%。

## B. 本分支把 Strata 接上同一套驗收（不改評分器）
`tools/strata_quality_bridge.py`：參考檔 → Strata golden 輸入（原始 token id 照抄，不重新斷詞）→ Strata 以 `NC_GOLDEN_TEACHER_K=256` 輸出每位置在參考 256 個 id 上的 logits → 轉成 Basalt 的文字列格式 → 直接用 **Basalt 未修改的 `score.py`** 評分（含 bootstrap 與 A/B 配對）。雲端以合成資料驗證：與參考相同時 KLD < 1e-5、Top-1 100%，加入擾動後明顯變差（`tests/test_quality_bridge.py`，用 Basalt `cc49115` 的 score.py 執行）。**Strata 的實際分數尚未量測（需 小豆 在 Mac 跑 E1Q）。**

## C. 官方規格要點（Mistral vLLM 實作，經 capy-flash `docs/maintainer/mistral5-model.md` 與 Basalt 文件轉述）與 Strata 對照（STATIC）

| 項目 | 官方／參考 | Strata Metal 現役 | 判讀 |
|---|---|---|---|
| 位置編碼 | NoPE（`rope_theta` 讀入不用） | NoPE | 一致 |
| 注意力 | 16 頭共用 1 個 KV 頭，D=256，縮放 1/16，無 sink、無 soft cap | 同 | 一致 |
| DSA 選鍵 | t+1 ≤ 2048 全看；否則 2048 個最高分，**平手取位置小者** | 同（`nc_dsa_topk`） | 一致；「取最早位置」是原生行為 |
| Indexer key／query | FP8 E4M3 group codec | key FP16、query FP32 | Strata 精度較高；選鍵在近平手處可能不同（E1Q 會反映） |
| Attention KV | **FP8 E4M3，128 一組、2 的冪次 scale**（`dsa.fp8_kv_cache`） | **Q4_0**（32 一組、4-bit） | **Strata 現役比原生格式更粗**；FP16 選項比原生更細 |
| 專家權重 | MXFP4（訓練格式） | MXFP4（GGML type 39，逐位元搬移） | 一致（STATIC＋既有 CPU 對照） |
| trunk 權重 | BF16 存放，服務時 MXFP8 | 由 GGUF 決定，型別未核對 | NOT_VERIFIED（E0-meta） |
| 採樣建議 | temperature 1.0、top_p 1.0、min_p 0.005；不建議懲罰 | 未指定時同此；懲罰回 400 | 一致；但要看 Hermes 實際送什麼 |
| 推理模式 | effort `low/high/max`，**不能關閉思考** | 另外接受 `none/off`，此時寫入空的 `[THINK][/THINK]` | **Strata 多了一個官方沒有的模式**（設定風險，E0 確認 Hermes 是否用到） |
| 多輪歷史 | v15：先前回覆**保留**其推理 | 客戶端送回 `reasoning_content` 才保留 | 取決於 Hermes 是否回傳（E0） |
| MTP | depth 3，驗證只保留一般解碼會產生的 token | DMTP5 k=1，僅 greedy | 一致性待 E6 |

## D. 社群回報（與「不得預設來源」的要求對應）
- ggml-org GGUF 討論：**IQ2_M（約 2.7 bpw）在推理題與程式題反覆循環**，同條件 Q4 正常；作者推測專家原為 MXFP4，2.7 bit 太少；另一引擎也重現，故懷疑不是 llama.cpp 程式錯誤；之後換上新版上傳後循環消失。設定 T 1.0／top_p 1.0／min_p 0.005、effort low、`-ctk q8_0 -ctv q8_0`、16K。→ 支持「低位元權重量化會誘發循環」這類**設定缺陷**。
- capy-flash 模型頁：提示超過約 35 萬 token 時，開頭的單一指令越來越常被忽略，約 52 萬 token 時 3/3 次改為抄寫或收尾；把問題重複放在提示結尾即可在 512K 與 1M 回答。→ 長距離指令遺忘的**模型原生**跡象（他們的引擎已通過上述 KLD 驗收）。
- vLLM issue #52673／PR #52677：社群提議在推理段偵測並打斷完全重複的循環（強制結束推理）。#58390 的「思考預算用完瞬間進入重複」是另一個模型（MiMo），與 Nano 無關，但提醒：**任何強制收尾思考的機制本身都可能製造循環**；Strata 的 serve 也有 wrap-up 文字（`REASONING_WRAP_UP`），Nano 的推理預算預設為 0（不啟用）需在 E0 確認。
- 尚未找到 Basalt 或 vLLM 上「Nano 長篇創作循環」的具體 issue 連結；使用者提到的社群回報本輪未逐一取得原文，以上只列有原文可查者。
