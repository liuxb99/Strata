# R1 公開資料調研：Qwen4-35B-A3B（UD-IQ4_XS）vs Mistral 5 Nano（NemoChonk-Nano-95B-A7B-Preview, MXFP4）

調研日期：2026-12-25。方法：只用 web search／公開網頁／公開 HF、GitHub 頁面。沒有跑任何模型，也沒有下載權重。
證據等級：**OFFICIAL**（廠商 model card、tech report、官方 repo）／**INDEPENDENT**（第三方 benchmark，有寫方法）／**COMMUNITY**（論壇、issue 個案）／**UNKNOWN**。
標記說明：
- [T] = 只看到 search 結果標題，正文因 GitHub 抓取限流未讀到。內容不可當成已證實。
- 「(stored copy YYYY-MM-DD)」= 抓取服務回傳的快照日期，該頁之後可能已更新。

---

## 1) 摘要比較表

| 項目 | Qwen4-35B-A3B | Mistral 5 Nano（NemoChonk-Nano-95B-A7B-Preview） |
|---|---|---|
| 總／活躍參數 | 35B total / 3B activated，另有 20B n-gram embedding 和 2B MTP（hub 合計約 57B）〔OFFICIAL, HF card〕 | 95.2B total / 6.7B active〔OFFICIAL, HF card〕 |
| 層數與注意力 | 40 層：`10 × (3 × (Gated DeltaNet → MoE) → 1 × (QSA → MoE))`。QSA 為 16Q/2KV，head 256，RoPE dim 64，indexer budget 2048 tokens〔OFFICIAL〕 | 72 sublayers；GDP（Gated DeltaProduct，3 Householder）linear attention 與 sparse MQA（16Q/1KV，d=256）混合；`nope:"nope"`；DSA top-k 2048、4 indexer heads、fp8 indexer、fp8 KV〔OFFICIAL, params.json〕 |
| 位置編碼 | QSA 使用 RoPE（rope dim 64）。theta 與 YaRN 在 card 中未寫〔OFFICIAL/部分 UNKNOWN〕 | sparse MQA 為 NoPE（`nope:"nope"`, `rope_head_dim:0`）。params.json 仍列 rope_theta 10000，`yarn:null`〔OFFICIAL〕 |
| Context | 1,048,576〔OFFICIAL〕 | 1,048,576；API 最多可輸出 256k tokens〔OFFICIAL〕 |
| MoE | 256 experts，8 routed + 1 shared〔OFFICIAL〕 | 512 experts，top-10 + 1 shared；NORMALIZED_SIGMOID；routed_scale 3.16；latent 768；「shortcut MoE」〔OFFICIAL〕 |
| MTP | 1 層，「trained with multi-steps」〔OFFICIAL〕 | 1 層，depth 3〔OFFICIAL〕 |
| 官方權重精度 | BF16 / FP8，另有官方 GGUF Q4_K_M/Q6_K/Q8_0〔OFFICIAL, HF blog〕 | trunk 為 MXFP8（fp8_e4m3 block-32, UE8M0），routed experts 為 MXFP4〔OFFICIAL〕 |
| 推理模式 | reasoning_effort = xhigh / high（預設）/ low / off〔OFFICIAL〕 | reasoning_effort = low / high / max，**無法關閉 thinking**〔OFFICIAL：card 寫預設 high；官方 vLLM fork README 寫預設 low，兩者矛盾〕 |
| 官方建議採樣 | Thinking：T=1.0, top_p 0.95, top_k 20, min_p 0, presence 0, rep 1.0。Non-thinking：T=0.7, top_p 0.8, top_k 20, presence 1.5〔OFFICIAL〕 | T=1.0, top_p=1.0, min_p=0.005，所有 effort 相同。**官方警告 top_p 0.95 會提高 endless generation 機率**；min_p 不是 server 預設，需每個 request 自帶〔OFFICIAL〕 |
| 官方對重複的建議 | presence_penalty 可設 0–2 以減少 endless repetitions，值高可能造成 language mixing〔OFFICIAL〕 | 只有 top_p 警告，沒有 presence／repetition penalty 建議〔OFFICIAL〕 |
| 中文支援 | model card 未列語言清單（not found）。tokenizer 沿用 Qwen3.5 BPE〔INDEPENDENT 檔案分析〕 | metadata 列 49 種語言，含 `zh`；「may underperform on languages beyond its supported set」〔OFFICIAL〕 |
| AA Intelligence Index | 24.7（xhigh）〔Mistral 引用 AA，見 Nano card〕 | 35.6（Max）〔OFFICIAL 自報，引用 AA〕 |
| Terminal-Bench 4.1 | 21.2〔OFFICIAL, Qwen card〕 | 32.8（AA Intelligence）/ 25.8（Coding Agent Index）〔OFFICIAL〕 |
| capy-flash agentic-bench（9 個私有 C++/CUDA 迴歸題） | OpenCode 0.32 [0.14–0.51]；Omega 0.47〔INDEPENDENT〕 | OpenCode 0.56 [0.38–0.73]；對 Qwen4 OpenCode 的 paired diff +0.24 [+0.09; +0.40]〔INDEPENDENT〕 |
| 量化保真度（使用者所用量化） | UD-IQ4_XS：mean KLD 0.0532，top-1 91.83%（Unsloth 自測）〔INDEPENDENT-vendor〕 | capy-flash MXFP4 對官方 vLLM：KLD 0.0025，top-1 98.4%。Basalt MXFP4/MXFP8 pack：KLD 0.00601，top-1 97.32%〔INDEPENDENT〕 |
| 公開的長程循環報告 | 多且明確：BF16 在 vLLM 與 oMLX 上都可重現「专门专门」loop（engine-independent）；100k+ agentic 出現重複 tool call 與重複句〔COMMUNITY〕 | 較少。官方 repo issue #41：「At very long context… continues an unterminated user sentence (“everything everything…”)」[T]；Strata Metal 0.1.90/0.1.91 多槽併發會損壞 context、reasoning 退化成無限 token loop [T]〔COMMUNITY〕 |
| 中文長篇創作 benchmark | not found | not found |

---

## 2) 各項詳述

### 2.1 架構與訓練

**Mistral 5 Nano**
- 規格：95.2B total / 6.7B active，72 sublayers，512 routed experts top-10 + shared expert，「GDP linear-attention hybrid」，1M context，n4-v6 / Tekken 262k vocab，接受文字與圖像輸入。〔OFFICIAL〕https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview （release 2026-12-17）
- `params.json`〔OFFICIAL〕https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json (stored copy 2026-12-21)
  - dim 3072；n_layers 72；attention 16 heads、head_dim 256、1 KV head；`nope:"nope"`；rope_theta 10000；`yarn:null`。
  - `dsa`：topk 2048、4 indexer heads、indexer head dim 128、`rope_head_dim 0`、`fp8_indexer:true`、`fp8_kv_cache:true`；sharing 列有 7 個 "full"。
  - `moe`：512 experts、active 10、shared 1、expert_hidden 4096、expert_latent 768、routed_scale 3.16、NORMALIZED_SIGMOID、load-balancing bias。
  - `gdp`：24 QK/V heads、qk dim 128、v dim 64、conv 4、3 Householder、softplus decay。
  - `unemb_logits_in_fp32:true`；`squared_relu_tanh_clamp_scale:16.0`；MTP 1 層 depth 3。
- 社群獨立移植筆記（NVFP4 port）列出的實作陷阱〔COMMUNITY〕https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/33
  - GDP 每個 block 做 3 次 rank-1 更新，「only the first of which applies the exponential decay」，decay 與 beta 須依「decay-then-beta」順序融合。
  - 「At ≤ 2048 tokens every key is selected」：短 prompt 永遠測不到 DSA top-k 截斷。
  - `A_log`、`dt_bias`、gate logits、`router_biases` 需維持 FP32；router bias 在 checkpoint 是 BF16，轉換時要升精度。
  - activation 為 `relu(16·tanh(x/16))²`；`hybrid_layer_pattern` 不能逐字元解析。
  - 「the exponential decay of the delta rule amplifies weight error」，因此邊緣層保留 BF16。
- 訓練：從零預訓練（無 base model），採「two-phase 70/30 data curriculum」；Muon 優化器，router 用 AdamW；MXFP8 精度；與 NVIDIA 透過 Nemotron Coalition 共同預訓練，Mistral 做 post-training。〔OFFICIAL〕card 與 https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview
  - **預訓練 token 數、資料組成、SFT 與 RL 細節：not found**（已查 card、release notes、mistral.ai/news/mistral-5、Unsloth 頁、AI Weekly）。
- 官方 vLLM fork〔OFFICIAL〕https://github.com/mistral/Mistral5-NemoChonk-Preview (stored copy 2026-12-17)
  - 自述為「reference implementation」，tokenizer 為 `tekken.json` v15，需要 `mistral-common >= 2.0.0rc1`。
  - **KV 預設 `fp8_ds_mla`（block_size 64）**，可改用 `--kv-cache-dtype bfloat16`。
  - 只驗證過 TP，「decode-context, data, and expert parallelism have not been validated」。
  - 驗證結果：GSM8K 97.0 / AIME25 94.2 / AIME24 96.7（effort high + MTP）。

**Qwen4-35B-A3B**
- 規格〔OFFICIAL〕https://huggingface.co/Qwen/Qwen4-35B-A3B (stored copy 2026-12-25)
  - 40 層，hidden 2048；Gated DeltaNet 為 32 V heads / 16 QK heads、dim 128。
  - QSA：16Q/2KV、head 256、RoPE dim 64；indexer 為 MQA（4 Q + 1 K），budget 512 blocks / 2048 tokens。
  - MoE：256 experts，8 routed + 1 shared，expert dim 512；gated residual 4 branches。
  - n-gram embedding 1,000 萬項（layer 2）；MTP 1 層；context 1,048,576。
- 沒有 tech report：「the release has no technical report」。檔案分析指出 backbone 形狀與 Qwen3.6-35B-A3B 相同，但權重不是其 fine-tune（5 個張量的 Pearson 相關約等於 0）；context 從 262,144 提高到 1,048,576。〔INDEPENDENT〕https://ai.satyajit.si/articles/qwen4-35b-a3b （2026-12-04，修訂 12-21）
- **預訓練 token、資料、RL：not found**（已查 HF card、HF blog qwen4.md、satyajit 分析）。
- tokenizer 注意事項：reference tokenizer 依賴 tiktoken 並需要 `trust_remote_code`。Jinja template「for backward compatibility only」，且可能產生與 reference 不同的 token IDs。〔OFFICIAL〕HF card
- 發布日 2026-12-04，Apache-2.0；12-08 更新官方 MTP。〔INDEPENDENT-vendor〕https://unsloth.ai/docs/models/Qwen4-35B-A3B

### 2.2 能力證據

- **AA Intelligence Index v5.0.2**（Mistral card 自報表）〔OFFICIAL，引用 AA〕
  - 總分：Nano(Max) 35.6 / Qwen4(xhigh) 24.7。
  - Terminal-Bench 4.1：32.8 / 21.2；FrontierCode 2.0：28.2 / 16.1；AutomationBench：70.2 / 57.9。
  - HLE-Diamond：24.6 / 11.1；AA-Omniscience non-hallucination：82.4 / 79.6。
  - 來源：https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- **Qwen card 自報**：GPQA Diamond 86.9，Terminal-Bench 4.1 21.2，Deep SWE 61.8。〔OFFICIAL〕
- **第三方彙整**（BenchLeader 2026-12-25 彙整各發布者數字，屬二手轉載）〔INDEPENDENT-aggregated〕https://www.benchleader.com/compare/mistral-5-nano-vs-qwen4-35b-a3b
  - LiveBench 2.0：64.5% vs 57.4%（Qwen 的 effort 不同）。
  - FrontierMath T1–3：77.5% vs 49.5%。
  - LiveBench Long Agentic：39.5% vs 24.7%。
  - Arena Creative Writing：Nano 1360（Qwen4 無資料）；UGI Writing：Qwen4 44.4（Nano 無資料）。
- **capy-flash agentic-bench**〔INDEPENDENT〕https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/docs/reports/agentic-bench.md (stored copy 2026-12-19)
  - 設定：9 個私有 C++/CUDA 迴歸題，每 run 80 步，由 Claude Opus 5 盲評。
  - Nano（MXFP4 release，capy-flash v0.18.0，2026-12-18，effort high，Mistral 建議採樣，1M ctx）：0.56 [0.38–0.73]；27 runs 中 1 個沒有 patch；39k tokens/task。
  - Qwen4（NVFP4，未送 effort 或 temperature）：OpenCode 0.32、Omega 0.47、Temple 0.42、pi 0.31。OpenCode 第一個 session 中 reasoning 佔 88% tokens，10 個沒有 patch 的 run 裡有 2 個在 32k 回覆上限時仍在推理。
  - Nano 的行為特徵：每步讀取的 tool output 較多（13.5k chars/step）、很早就編輯（median 第 16.5 步）。
  - Nano 在 131k context 時 OpenCode 每約 7 步就 compaction 一次，且「reread the same files」，這些 run 被丟棄；改用 1M 重跑後沒有 compaction。
- **Chinese（C-Eval／CMMLU／中文寫作）：兩模型皆 not found**（已查兩份 card、BenchLeader、datalearner／CSDN 搜尋）。
  - 唯一相關的是 pcrookie 用 3 題 OpenRouter 小測：Nano 全程使用繁體中文且答對。〔COMMUNITY〕https://pcrookie.com/mistral-5-nano-flash-guide/ （2026-12-18）
- **長篇創作 benchmark（EQ-Bench Creative／Longform、LongWriter）：兩模型皆未上榜**（benchmarkalmanac 2026-12-23 刷新、noometry、evals.report 均查無）。
- **Tool calling（BFCL／tau-bench）**：Nano not found。Qwen4 UD-IQ4_XS 的 BFCL v3 AST 為 0.868（Unsloth 自測）。〔INDEPENDENT-vendor〕

### 2.3 Nano：長篇重複／循環／退化相關公開報告

依引擎整理：

- **官方 vLLM fork**〔OFFICIAL〕https://github.com/mistral/Mistral5-NemoChonk-Preview
  - 「Lower `top_p` values such as `0.95` increase the chance of endless generations.」
  - min_p 需由 client 傳入。
  - 這是目前唯一的官方防循環建議。
- **官方 repo issue #41** [T]：「At very long context, NemoChonk Nano continues an unterminated user sentence instead of starting its turn ("everything everything everything...")」〔COMMUNITY〕https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/41 ——正文未讀到（限流），根因與官方回覆不明。
- **vLLM 官方 recipe**：沒有列任何 loop／repetition 已知問題。〔OFFICIAL〕https://recipes.vllm.ai/mistralai/NemoChonk-Nano-95B-A7B-Preview
  - 支援需 vLLM ≥0.37.0（nightly，PR #75326）。
  - GSM8K 97.0–97.5%；recall 測到 95K–880K。
- **vLLM thinking budget**：#76169 [T]「thinking_token_budget silently fails for Mistral/Tekken… encodes [THINK]/[/THINK] into BPE subwords」，修正 PR #76178 [T]。影響：reasoning 上限失效，可能導致超長推理。〔COMMUNITY〕
- **vLLM #52673／#52677 並非 Nano 專屬**：兩者是 Qwen3.8-27B 的通用 reasoning loop breaker（2026-08～09）。#52677 狀態為 changes requested，維護者表示「v1 model runner path which is now deprecated」。〔COMMUNITY〕
- **llama.cpp**
  - #35027 是 feature request，沒有品質報告。
  - PR #35028（ngxson）在 2026-12-17 快照時是 draft，checklist 中「[ ] DSA support」「[ ] DSA long context (need investigation)」未勾。**也就是說，當時的 llama.cpp Nano 路徑未實作 DSA top-2048 截斷。** 超過 2048 tokens 後，注意力計算可能與官方 sparse 版本不同（推論，未證實；之後狀態未讀到）。
  - PR #35052 於 2026-12-18 合併（MTP 內嵌），作者自述「Both layouts accepted 0/20 drafts on each slice」「Full weights were not tested」。
  - ggml-org GGUF：MXFP4 experts + Q8_0 其他張量，需 PR #35028 和 #35052。
  - 來源：https://github.com/ggml-org/llama.cpp/pull/35028 ；https://github.com/ggml-org/llama.cpp/pull/35052 ；https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF
- **聊天模板不一致**〔INDEPENDENT-vendor〕https://unsloth.ai/docs/models/mistral-5-nemochonk
  - Unsloth 指出「ggml's official template only matches 255 / 301 conversations against mistral_common」，Unsloth 版為 292/301，fork 版為 301/301。
  - 剩餘差異來自 tool 參數 JSON 重新序列化、或使用者文字中含字面 `[INST]`。
  - **這是可驗證的配置缺陷來源**：若引擎用 GGUF 內嵌 Jinja 而不是 mistral_common，prompt token 可能與官方不同。
- **Basalt**〔INDEPENDENT〕
  - 對 Mistral vLLM fork（commit 16916ca8，BF16 activations/KV）的結果：KLD 0.00601±0.00016，top-1 97.32%，PPL ratio 1.0053（`--kv fp8 --spec 0`）。
  - 分類別 KLD 中「long」最高，為 0.0100。
  - 測試 max context 為 34000，沒有逐 context 長度的結果，也沒有提到 loop。
  - 來源：https://github.com/jesdga95/basalt/blob/main/docs/precision/mistral5.md ；https://huggingface.co/jesdga/Mistral-5-Nano-Basalt
- **capy-flash 數值保真度（使用者指定參考）**〔INDEPENDENT〕
  - 對照：Mistral 自家 vLLM serving，資料為 basalt-quality-v2（491k tokens）。
  - 結果：mean KLD **0.0025**，top-1 **98.4%**。
  - 方法上限：basalt 套件為 417 段對話、greedy、thinking on、prompt 要求 effort low、`--quality-max-context 34000`。**此驗收只覆蓋 ≤34K 的 teacher-forced 單步分布，不涵蓋 256K 長 context、長篇自由生成、多槽併發或 KV 量化。**
- **Strata（Niko1221/Strata，strata-nemochonk）**〔COMMUNITY〕
  - #10524：strata-nemochonk 0.1.87 在長 prefill（約 2K～15K tokens 起）後輸出退化為 `<unk>`／`<SPECIAL_xxx>`，CUDA 上有人回報 looping，Apple M2 Max Metal 上日文輸出損壞。由 commit `04fead52f` 修正，隨 engine 0.1.88 發布（HIP/CUDA 有人驗證；Metal 是否修正，討論串中仍在問）。https://github.com/Niko1221/Strata/issues/10524
  - #11118 [T]：「Metal engine 0.1.90/0.1.91: concurrent multi-slot generation corrupts context — reasoning degenerates into infinite token loops (0.1.83 is clean)」。**與使用者 4 槽 Metal 部署高度相關，正文未讀到，須直接核對。** https://github.com/Niko1221/Strata/issues/11118
  - PR #10644 [T]：「nemochonk metal: fix NaN logits after prefill on M1 (MPS result buffer across a 2 GiB address boundary)」。
  - PR #10719 [T]：NemoChonk community consolidation（ncx、serve、Metal…）。
  - docs/NEMOCHONK.md (stored copy 2026-12-23)：
    - Nano KV 只提供 `--kv bf16|q8_0|q4_0`，**沒有官方的 FP8 KV 選項**。
    - MTP depth 1..5，聲稱「bit-exact greedy + exact speculative sampling for --temp > 0」，但未描述 acceptance rule。
    - KL 驗證是**引擎版本之間互比**（192-token prompt，KL 2.11e-08），不是對官方 vLLM。
    - 文件未涵蓋 Metal 與多槽。
    - 來源：https://github.com/Niko1221/Strata/blob/main/docs/NEMOCHONK.md
  - Strata 自家 pack（HF strata-engine）：Ultra 為 4.02 bpw routed experts（不是 MXFP4 的 4.25 bpw，疑似重新量化），KLD 0.0097、top-1 98.25%，但只算 5,760 個 teacher-forced tokens。DMTP5 drafter 為「Extends the original 3-token MTP head to 5 steps」，即非官方的 depth 擴充。https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata
- **其他引擎** [T]〔COMMUNITY〕
  - 1CatRT #2000「Serve V2 Mistral5 loops」。
  - Basalt-Ampere #78（sm86 出現 `<unk>` 與「endless spam」）。
  - TandemEngine #186（「reasoning hitting max_tokens」）。
  - omlx #6615（json_object 遮蔽 [THINK]）。
  - omlx #6990（已讀）：Nano 模板忽略 `preserve_thinking`，歷史 `[THINK]` 每輪重送。39 輪內 context 從 20k 增至 178k，其中 reasoning 佔 17.5%。修正 PR #7025 審查中。
- **使用者口碑**〔COMMUNITY〕
  - HF #24：「thinking exceeds the length of the response」。
  - HF #56：1M recall 5/5，但後來 6 次中有 2 次失手，266K 起答錯「哪個 fact 最靠近結尾」；low effort 時簡單題也用滿 600 thinking tokens。
  - HF #25：M4 Max、MLX MXFP4、mlx-lm 去掉 MTP；coding 12 題過 11 題。
- **重新上傳權重或官方修正：not found。** HF #132 有評論者提到 Qwen4 的 12/7–8 更新只動 MTP，那是 Qwen 不是 Nano。

### 2.4 Qwen4：重複／循環與量化品質

- **官方**：presence_penalty 0–2「to reduce endless repetitions」，值高會「language mixing」。thinking 模式預設 presence 0，non-thinking 為 1.5。建議 reasoning 上限 262,144 tokens、final 131,072。〔OFFICIAL〕https://huggingface.co/Qwen/Qwen4-35B-A3B
- **HF #132**〔COMMUNITY〕https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/132
  - 官方 BF16 權重 + BF16 KV，在 vLLM 與 oMLX 上皆重現 thinking 陷入「专门专门…」。
  - 重現率：vLLM 9/40（6 連以上 7/40）；在約 242K 原始 context 時 vLLM 17/30。
  - 機制假說：英文 thinking 中 code-switch 成中文詞，再經 preserved thinking 自我強化。
  - presence 1.25–1.5 時中文洩漏為 15/266，presence 0 時為 2/260。
  - 無官方回覆。
- **HF #179**（在 **Strata 引擎**上量測）〔COMMUNITY〕https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/179
  - 112k–165k agentic context 下，Q8_0 與轉換 pack 的 loop 率相同（各為 2/8 strict）。KV fp16 與 int8 也無差異。
  - 舊 tool-result 重播時 15/20，清空後 7/20（p=0.0248），但 prompt 長度有混淆因素。
- **QwenLM/Qwen4 #34**：官方 Q4_K_M + q8_0 KV，在約 100k+ context 下重複相同 tool call 3 次以上、重複句子；在 Hermes desktop agent harness 上回報，無官方回覆。〔COMMUNITY〕https://github.com/QwenLM/Qwen4/issues/34 （2026-12-18）
- **Niko1221/Strata #9003**：將 layer 39 `attn_output` 的 head 9/12 歸零後，230K–288K 間 0 loops。n=1，未經獨立驗證，且 #34 回報此法對 tool-call loop 無效。〔COMMUNITY〕https://github.com/Niko1221/Strata/issues/9003
- **unsloth GGUF #32 Tool calling loops**：UD-IQ4_XS 等多個量化都有人遇到。用官方採樣者有人回報無 loop；也有人建議 rep-penalty 1.2、DRY 0.7、KV 改 q8 而不是 q4。〔COMMUNITY〕https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/32
- **Unsloth 量化數據**〔INDEPENDENT-vendor〕https://unsloth.ai/docs/models/Qwen4-35B-A3B （更新 2026-12-08）
  - UD-IQ4_XS：mean KLD 0.0532，top-1 91.83%，accuracy 95.2%（比 BF16 低 0.1）；long context 32K/64K/128K 皆 1.000。
  - 「We found smaller quants to sometimes loop」。
  - 對比：同站 Nano 的 UD-Q4_K_XL（保留原生 MXFP4 experts）KLD 0.0016、top-1 98.28%。**同為約 4-bit，使用者的 Qwen4 IQ4_XS 偏離參考約為 Nano MXFP4 的 20–30 倍（以 KLD 計）**；這是兩家各自的評測集，只作量級參考。
- **Strata #8378** [T]：「Qwen4-35B-A3B Japanese output drifts into Traditional Chinese – an engine-level logit-bias guard fixes it」。
- **Qwen4 中文長篇品質：not found**（無 Chinese 寫作評測）。

### 2.5 Nano 的語言訓練與中文

- model card metadata 有 49 種語言，`zh` 是第 10 項；正文寫「roughly 50 supported languages」，未區分繁簡。〔OFFICIAL〕https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/README.md
- 各語言資料比例與 token 量：not found。官方 benchmark 沒有任何多語或中文項目（mistral.ai/news/mistral-5 的表格只有 agentic、cyber、coding）。〔OFFICIAL〕
- Unsloth 的量化評測集包含 Chinese、Japanese 子集，但未公開分語言數字。〔INDEPENDENT-vendor〕
- 社群 HF #29：「writing a novel with a fixed ending」在英文與中文「at least worked」，韓文與日文則「causal relationship of the conversation broke down」；另一位回覆者觀察到西班牙文、阿拉伯文、印地文 stray tokens 「rather frequently」。〔COMMUNITY〕https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions/29
- 結論：中文在官方支援清單內，但**沒有任何公開的中文長篇創作量化證據**。「主要以英文／歐洲語言訓練」這一說法在官方來源中無法證實，也無法否定（UNKNOWN）。

---

## 3) 未找到／不確定清單

1. Nano 預訓練 token 數、資料語言比例、SFT/RL 細節（查過 card、release notes、mistral.ai/news、Unsloth、AI Weekly）→ not found。
2. Qwen4 預訓練 token、語言數、RL（無 tech report）→ not found。
3. 兩模型的 C-Eval／CMMLU／中文寫作分數 → not found。
4. 兩模型的 EQ-Bench Creative／Longform、LongWriter 成績 → 未上榜。
5. 官方 repo issue #41（Nano 長 context 「everything everything」）的正文、根因、官方回覆 → 限流未讀到 [T]。
6. Niko1221/Strata #11118（Metal 多槽併發造成 loop）的正文、bisect 結果、修正版本 → 限流未讀到 [T]。**最優先人工核對。**
7. 1CatRT #2000、vLLM #76169/#76178、TandemEngine #186、Basalt-Ampere #78、Strata PR #10644/#10719 → 只有標題 [T]。
8. llama.cpp PR #35028 在 12-17 之後是否補上 DSA（top-2048）→ 只讀到 12-17 快照。
9. reasoning_effort 預設值：card 與 Unsloth 寫 high，官方 vLLM fork README 寫 low → 互相矛盾，以實際 server 為準需核對。
10. Nano 是否有官方 Jinja chat template：fork 依賴 mistral_common，GGUF 內嵌模板與 mistral_common 不完全一致（255/301）。使用者 Strata 用哪一種 → 需原始碼核對。
11. capy-flash 的 KLD 0.0025 是否包含 MTP 或 KV 量化 → 報告只寫「Mistral's own vLLM serving」與 basalt-quality-v2，配置細節 UNKNOWN。
12. Strata 的「MXFP4_MOE」build 與 strata-engine「Ultra 4.02 bpw」的關係 → UNKNOWN（需核對實際 SHA）。

---

## 4) 來源清單

OFFICIAL
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/README.md
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json
- https://github.com/mistral/Mistral5-NemoChonk-Preview
- https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/41 [T]
- https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview
- https://mistral.ai/news/mistral-5
- https://recipes.vllm.ai/mistralai/NemoChonk-Nano-95B-A7B-Preview
- https://huggingface.co/Qwen/Qwen4-35B-A3B
- https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md
- https://github.com/ggml-org/llama.cpp/issues/35027
- https://github.com/ggml-org/llama.cpp/pull/35028
- https://github.com/ggml-org/llama.cpp/pull/35052
- https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF

INDEPENDENT
- https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/docs/reports/agentic-bench.md
- https://github.com/jesdga95/basalt/blob/main/docs/precision/mistral5.md
- https://huggingface.co/jesdga/Mistral-5-Nano-Basalt
- https://huggingface.co/datasets/jesdga/basalt-quality-v2
- https://unsloth.ai/docs/models/mistral-5-nemochonk
- https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF
- https://unsloth.ai/docs/models/Qwen4-35B-A3B
- https://ai.satyajit.si/articles/qwen4-35b-a3b
- https://www.benchleader.com/compare/mistral-5-nano-vs-qwen4-35b-a3b
- https://www.benchmarkalmanac.com/benchmarks/eqbench-longform-writing/
- https://noometry.com/benchmarks/eqbench-creative-writing
- https://evals.report/benchmarks/eq-bench?tab=scores
- https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata（引擎作者自測）
- https://github.com/Niko1221/Strata/blob/main/docs/NEMOCHONK.md（引擎作者自述）

COMMUNITY
- https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/discussions （#21 #24 #25 #29 #33 #44 #56 #57）
- https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/discussions
- https://github.com/Niko1221/Strata/issues/10524
- https://github.com/Niko1221/Strata/issues/10114
- https://github.com/Niko1221/Strata/issues/11118 [T]
- https://github.com/Niko1221/Strata/pull/10644 [T]
- https://github.com/Niko1221/Strata/pull/10719 [T]
- https://github.com/Niko1221/Strata/issues/9003
- https://github.com/Niko1221/Strata/issues/8378 [T]
- https://github.com/jundot/omlx/issues/6990
- https://github.com/jundot/omlx/issues/6615 [T]
- https://github.com/1CatAI/1CatRT/issues/2000 [T]
- https://github.com/TandemLLM/TandemEngine/issues/186 [T]
- https://github.com/dunkman/Basalt-Ampere/issues/78 [T]
- https://github.com/vllm-project/vllm/issues/52673
- https://github.com/vllm-project/vllm/pull/52677
- https://github.com/vllm-project/vllm/issues/76169 [T]
- https://github.com/vllm-project/vllm/pull/76178 [T]
- https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/132
- https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/179
- https://github.com/QwenLM/Qwen4/issues/34
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/32
- https://www.artificialignorance.net/qwen4-looping-fix-repetition-endless-thinking/
- https://github.com/HuggerHustle/ai-radar/issues/534
- https://pcrookie.com/mistral-5-nano-flash-guide/
- https://news.ycombinator.com/item?id=50940325
- https://ai-on-x.takushio2525.com/en/articles/20261219-strata-v0-2-35-nemochonk-nano/

未能讀取：
- https://zhuanlan.zhihu.com/p/2118845358675595983（robots_disallowed）
- GitHub 多頁因抓取服務限流未讀（已標 [T]）
