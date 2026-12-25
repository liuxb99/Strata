# 01 原始碼審查（靜態，未在 Mac 執行）

審查對象：`research/nano-mxfp4-p4-20261225 @a8446f2`（今日最新的 MXFP4 Metal 引擎；`nano-mxfp4-metal`、`nano-mxfp4-memory-r1` 的引擎部分與它只差 p4 的 DMTP 歷史縮減），以及 `terminal/serve` 的 Nano 路徑。逐行出處見 `evidence/source-refs.txt`。
**現役 8080 實際跑的是哪一個 binary／source SHA，本輪沒有實測**，由 E0-Mac（`tools/mac_preflight.sh`）取得後與本文件比對；若不同，本文件結論須重審。

標記：**STATIC** = 讀原始碼得出、未實測；**EXISTING** = 引用既有分支內 小豆 的實機紀錄；**NOT_VERIFIED** = 尚無證據。

## S1 位置編碼：文字模型沒有 RoPE（STATIC）
- 架構：40 個 block = 32 個 GDP（Gated Delta Product 線性注意力，遞迴狀態，本身不含位置）＋ 8 個 DSA MQA（16 個 query head 共用 1 個 256 維 K/V，`NoPE`）＋ MoE 512 選 10。`nc_config.hpp:21`「Full/Sparse MQA NoPE attention」、`nemochonk_dsa_mqa.metal` 標頭「Zero-RoPE (NoPE)」。
- 在 Metal 與 CUDA 文字路徑全文搜尋 rope／rotary／yarn／theta：沒有任何命中（僅 Pixtral 視覺編碼器有 2D RoPE，與文字生成無關）。
- 注意力縮放是固定常數 `0.0625 = 1/√256`（`nc_kernels.metal nc_dsa_attn`、`nc_dsa_q4_msl.hpp`），不隨位置或 ctx 改變；沒有 YaRN／Llama-4 式溫度縮放。
- 結論：問題 1、5 所說的「256K 配置下 RoPE／scaling 是否正確」在這個模型上**不成立**：沒有 RoPE 可以設錯。剩下要查的是「ctx 設定是否改變任何其他運算」，見 S2。
- 未確認：模型官方規格是否要求某種與位置有關的縮放而 Strata 沒實作（見 S5）。

## S2 `--ctx 262144` 進入計算的所有地方（STATIC，待 E1 實測）
`maxctx` 在 Metal 引擎只出現在：
1. 緩衝區大小：K/V cache、indexer cache 各 `maxctx × row_bytes`；`SCORES = scores_bq × maxctx × 4`。
2. `nstride = maxctx`：indexer 分數矩陣的列距（只是排列方式，讀寫同一套索引）。
3. `scores_bq = min(TMAX, 256, 256MiB/(maxctx×4))`：一次算幾個 query 的 top-k。ctx ≤ 256K 時第三項 ≥ 256，所以 16K、32K、64K、128K、256K **全部等於 256**；只有 ≥512K 才會變小。
4. 載入時若工作集不足，引擎會把 ctx 自動減半（`stepping down context`）。這會讓「設定 256K」實際不是 256K；E0／E1 腳本會檢查這行 log。
5. DMTP 深度只在接近 ctx 上限時被截短。

因此靜態預測：**同一 token 序列、同 KV 格式，16K～256K 的 logits 應逐位元相同**；256K 設定不應在生成初期改變模型運算。這是可被實測推翻的預測，E1 直接檢驗（含同組重跑一次的決定性基準）。

## S3 DSA 稀疏注意力在 2048 token 切換（STATIC，影響 NOT_VERIFIED）
- 第 p 個位置看得到 p+1 個 key；`n ≤ 2048` 時 8 個注意力層看全部 key，`n > 2048` 時只看 indexer 選出的 2048 個（`use_sel = n > 2048u`）。這個門檻與 ctx 設定無關。
- indexer 分數 = Σₕ wₕ·ReLU(qₕ·k)，大量位置會剛好是 0；平手時 `nc_dsa_topk` 取**位置最早**的（決定性、與 CUDA `k_topk_det` 一致）。若正分數少於 2048 個，剩下名額會給最前面的 token（提示詞開頭），**不保證包含最近的 token 或自己**。
- 是否符合模型原生規格：本 repo 沒有官方參考實作可對照，NOT_VERIFIED。
- 時間點吻合：一篇約千字，第三、四篇時累積長度正好跨過 2048 token 附近。這只是巧合的線索，不是證據；E3 量測每步選到的 key 分布，E5 量測退化起點與 2048 的關係。

## S4 KV 精度（STATIC＋EXISTING）
- Metal 只有兩種 DSA KV：`fp16`（512 B/列）與 `q4_0`（block 32、FP16 scale、144 B/列）；indexer key 一律 FP16。**Metal 沒有 INT8 KV**。現役是 `q4_0`（EXISTING：`Q4-KV-MAC-DEPLOYMENT` 實機 log `format=q4_0 context=262144`）。
- 既有驗證只有合成資料 cosine 0.996 與 32K needle 單題；部署文件自己寫「完整數值 Q4 vs FP16 長文 NOT_VERIFIED」。同文件記錄 DMTP 接受率 FP16 54.7% → Q4 47.3%（不同生成內容，不可當因果，但值得追）。
- 本分支新增研究選項 `--kv fq8_0`：K/V 先過 GGML Q8_0 量化再以 FP16 存放，數值等同 Q8_0 cache（多一次 FP16 捨入，≤2⁻¹¹ 相對誤差，與 FP16 cache 本身相同），記憶體仍是 FP16。只在指定時啟用；官方 metallib、`nc_dsa_q4_msl`、預設路徑不變。**雲端無法編譯 Metal：UNBUILT，需 小豆 在 Mac 編譯並跑 fixture。**
- CUDA 引擎另有真正的 `--kv bf16|q8_0|q4_0`（E8 對照用）。
- 官方參考（Mistral vLLM，見 02 C）的注意力 KV 是 **FP8 E4M3、128 一組、2 的冪次 scale**。所以現役 Q4_0 比模型原生 KV 更粗，FP16 比原生更細；Basalt 在同參考下量到 `--kv int8` 與 `--kv fp8` 的 KLD 差異落在誤差內，Q4_0 則沒有任何引擎的公開量測。

## S5 GGUF metadata：Metal 只讀 3 個 key（STATIC）
Metal 的 GGUF 載入只讀 `general.alignment`、`nemochonk.block_count`、`nemochonk.expert_count`，其餘維度、eps、topk、ctx 全部寫死。CUDA 版另外會讀例如 `nemochonk.ssm.decay_lower_bound`（Flash-422B 為 -20）。若 Nano 的 GGUF 帶有 Metal 沒用到的 key（例如某種縮放、decay 下限），Metal 會默默忽略。E0-meta 用本分支 `tools/gguf_meta.py` 列出全部 key 與各 tensor 型別，與上述清單比對。decay 下限 -20 對應 e⁻²⁰≈2×10⁻⁹，即使漏掉數值影響也極小，但仍列入核對。

## S6 採樣與聊天模板（STATIC）
- 引擎只收 `temperature / top_p / min_p / top_k / seed`；serve 對 `repetition_penalty / frequency_penalty / presence_penalty` 直接回 400（`REFUSED`，理由引用模型卡：懲罰會壓壞結構 token）。所以「Hermes 加了懲罰卻被默默忽略」不可能；若 Hermes 送了懲罰，請求會失敗而不是退化。
- 請求未指定任何採樣時，serve 套用模型卡：`temperature 1.0, top_p 1.0, min_p 0.005`；Nano 不在 `GREEDY_FOR_DRAFTS`，所以不會被改成 greedy。
- `temperature 0` 才走 greedy；**DMTP5 只在 greedy 請求啟用**。若 Hermes 用 temperature 0 或很低溫，長篇創作出現循環是 greedy 解碼的已知行為，與引擎正確與否無關；E0 會告訴我們 Hermes 實際送了什麼。
- 推理等級預設 `high`（`DEFAULT_REASONING`），模板為 Tekken v15（`nemochonk_dialect.py`），未見文字長度相關分支。
- **與官方不同的一點**：Strata 接受 `reasoning_effort` 為 `none/off/false/disabled/no`，此時不寫 `[MODEL_SETTINGS]`，並在回覆前預填空的 `[THINK][/THINK]`（`finish_prompt`、`NONE_PREFILL`）。官方 vLLM recipe 寫明「thinking can't be turned off」，capy-flash 與 Basalt 都把 `none` 對應到 `low`。若 Hermes 送的是 `none`，模型就在訓練時沒見過的格式下寫長文。屬**設定風險**，E0 確認。
- 多輪時，先前回覆的推理只有在客戶端把 `reasoning_content` 送回時才會寫回歷史；官方 v15 格式是保留。Hermes 是否送回，E0 確認。
- 取樣器本身（`sample_token`）：先取前 2048 個候選（或 top_k），min_p 再 top_p，最後以 xorshift RNG 抽樣；對 T=1.0、min_p 0.005 而言候選截在 2048 個不影響實際機率質量。STATIC 無異常。

## S7 MXFP4 權重解碼（STATIC＋EXISTING）
- `NC_GGUF_MXFP4`：E8M0 → `GGML_E8M0_TO_FP32_HALF`（e<2 時 `0x00200000<<e`，否則 `(e-1)<<23`），配合「加倍」的 E2M1 表 {0,1,2,3,4,6,8,12,…}；低 nibble 是 0～15、高 nibble 是 16～31；每 lane 解 8 個連續值。與 GGML block_mxfp4 規格一致。
- EXISTING：`nano-mxfp4` README 記錄 CPU 對照 1,089,536 個值逐位元相同、Metal 合成 fixture 311,296 值相同。這證明「解碼」正確，不證明整條前向計算與參考實作一致（E2/E8 處理）。
- 只有專家權重是 MXFP4；其餘 trunk 權重的格式由 E0-meta 列出。

## S8 對話快取與四槽隔離（STATIC）
- 單槽：新請求的 token 前綴必須與快取**完全相同**才沿用狀態，否則整個 `reset()`（GDP 遞迴狀態、KV 都清掉）；圖片請求永不沿用。沒有「部分沿用造成狀態錯位」的路徑。
- 四槽：每槽有自己的 KV、GDP 狀態、MTP ring 與 scratch，只共用唯讀權重；`identical_to` 檢查會拒絕格式不一致的槽。`--serve-q8-head-cohort` 會把多槽的 LM head 合在一起算，這是唯一跨槽共算的地方，E7 檢查。

## S9 DMTP5（STATIC）
只在 greedy 啟用，宣稱輸出與一般 greedy 完全相同（驗證以 argmax 比對）。p4 分支把 k 固定為 1 並縮減歷史緩衝。E6 以同一提示詞 greedy 生成 1024 token，比對有無 drafter 的 token 序列。

## S10 Hermes-UL7（NOT_VERIFIED）
UL7 是 RTX 4060 8 GB 的 Windows 機，本身跑不動 95B 模型，**推測**它透過網路呼叫 Mac 8080，但也可能接到別的端點或模型。雲端連不到 UL7；E0 由 Hermes 執行 `tools/ul7_probe.py` 取得實際 model、base_url、採樣參數與該次執行的 token 用量。
