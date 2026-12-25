# 02 原始碼逐函數審查（R1，純靜態）

審查基準（全部為 liuxb99/strata 公開分支，只讀）：

| 代號 | 分支 / SHA | 用途 |
|---|---|---|
| LIVE | `research/nano-metal-kv-q8-20261225` @ `f18d75680300d22dcbf8372e26a37ae06765279a` | 依該分支 README 的「真實部署回執（17:47）」，這是目前 8080 現役的 Nano 引擎與 serve（Q8_0 DSA KV、4 槽、MXFP4、DMTP5）。本研究分支即以此 SHA 為底，只加文件。 |
| P4 | `research/nano-mxfp4-p4-20261225` @ `a8446f2` | R0 所依據的較新 MXFP4 分支；**不是** LIVE 的祖先（`git merge-base --is-ancestor` 為否）。差異主要是 k=1 DMTP 歷史縮減，只影響 greedy。 |
| CAPY | `valeriodolci/capy-flash` @ `ea332f8` `docs/maintainer/mistral5-model.md` | 由 Mistral 官方 vLLM fork 推導的數學規格，作為「官方實作」對照。 |
| BASALT | `jesdga95/basalt` @ `cc49115` | 官方 vLLM 對照驗收方法（KLD/Top-1）。 |
| HERMES | `NousResearch/hermes-agent` @ `110042b2` | 公開版 Hermes 的請求參數行為。使用者實際的 Hermes 設定**未讀**（私有）。 |

路徑縮寫：`M/` = `engine/src/nemochonk/pack/metal/`；`S/` = `terminal/serve/`；`QM/` = `engine/metal/`（Qwen4 Mac 引擎）。

判定欄：✅ 與官方一致　⚠️ 有差異但影響有限　❌ 有實質差異　❓ 現役設定未知，無法判定

---

## 1. Tokenizer、Chat Template、Thinking

| 項目 | Strata 位置 | 官方（CAPY §Chat format v15） | 判定 |
|---|---|---|---|
| v15 格式：`<s>`、`[MODEL_SETTINGS]{"reasoning_effort": …}`、`[INST]…[/INST]`、`[THINK]…[/THINK]` | `S/nemochonk_dialect.py`；E2E 測試 `S/test_nemochonk_serve_e2e.py:182-184` 斷言 `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Say hi[/INST]`，且 `<s>`、`[MODEL_SETTINGS]` 為控制 id 1、36 | 同 | ✅（R0 已核） |
| reasoning_effort 預設 | `S/nemochonk_kind.py:97` `default_effort`：設定檔的值，否則 high | model card 寫 high；官方 vLLM fork README 寫 low（兩者矛盾，見 01_PUBLIC_RESEARCH） | ⚠️ |
| `reasoning_effort: none` | Strata 接受 none/off：略過 `[MODEL_SETTINGS]` 並預填空的 `[THINK][/THINK]`（R0 01_SOURCE_AUDIT） | 官方 server 把 none/off/minimal/low 都對應為 low（CAPY 行 576-579）；官方 thinking 不可關 | ❌ 非官方模式。若 Hermes 或設定用 none，模型進入訓練時沒見過的提示形態 |
| 歷史 reasoning | 只有 client 回傳 `reasoning_content` 才保留 | v15 assistant 為 `([THINK]…[/THINK])text`；是否保留由 client 決定 | ⚠️ HERMES 對不讀 reasoning 的路由會剝除（`agent/transports/chat_completions.py` 的 `strip_reasoning`）。單次長篇生成不受影響 |
| OpenCC 輸出轉換 | `S/server.py:5733` opt-in；repo 內無 `opencc.txt`，預設關 | 無 | ❓ 若現役有開，只影響顯示文字與下一輪歷史，不影響單次生成 |

## 2. Sampler、temperature、top-p、top-k、penalty、seed

### 2.1 Serve 層（LIVE）

```python
# S/server_parts/http_api.py:693
MODEL_CARD_SAMPLING["nemochonk"] = {"thinking": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}, "instruct": {...同...}}
# S/server_parts/http_api.py:679
"qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}
# S/server.py:8020   優先序：請求 > POST /settings 共用設定 > 設定檔 sampling 區塊 > model card
defaults = {**card, **self.sampling_defaults, **self.shared}
# S/server.py:12450
svc.model_arch = cfg.get("arch") or "qwen4exp"
```

| 發現 | 證據 | 數學 / 影響 | 判定 |
|---|---|---|---|
| **F-S1 無 `arch` 時 Nano 吃到 Qwen 的採樣卡** | `model_arch` 只看 `cfg["arch"]`（`S/server.py:12450`），缺省為 `qwen4exp`；Nano 身分卻由 exe 名判定（`S/nemochonk_kind.py:73-80`）。`_autocorrect_shape_config`（`S/server.py:11784`，nemochonk 分支 11822）只在模型檔名含 `nemochonk` 時補 `arch`。同時 `S/server.py:12464` 的啟動訊息**一律**印「temperature 1.0, top_p 1.0, min_p 0.005」。E2E 測試全部帶 `"arch": "nemochonk"`（`S/test_nemochonk_serve_e2e.py:127`），無缺省案例 | 觸發時 thinking 請求得到 T 1.0、**top_p 0.95**、**top_k 20**、**無 min_p**。官方 fork README 明言 top_p 0.95 會提高 endless generation 機率。instruct 卡的 presence_penalty 1.5 會被 nemochonk 的 `sampling_keys`（`S/server.py:1802-1826`，無 `_penalty_keys`）靜默丟掉 | ❌ 原始碼已證實的條件式缺陷；**現役是否觸發未確認**（需讀現役設定檔的 `arch` 與模型檔名） |
| **F-S2 未給 seed 時每個請求都用 seed 42** | `S/server.py:1818-1820` nemochonk 分支只在 `seed > 0` 時送 `seed=`；引擎 `M/nc_engine.mm:4434` `SamplerCfg::seed = 42`；`M/nc_engine.mm:5147` 每個請求 `Rng rng(sc.seed)` 重新起算 | 所有無 seed 請求共用同一條均勻亂數序列 u₁,u₂,…。逆 CDF 取樣下，第 t 步選第幾名由 u_t 決定，於是「哪些位置取高機率字、哪些位置取尾部字」在每個請求都一樣。靜態模擬（`tools/seed_corr.py`）：兩個形狀相近的分布在同一位置選到同名次的機率，共用序列 0.255，獨立種子 0.053（約 5 倍）。若 Hermes 分多次請求逐篇生成，每篇開頭都用同一段 u 序列 | ❌ 與官方 vLLM（無 seed 時每請求隨機）不同。是「不同主題落入相同模板」的可能放大因子，不會單獨造成單篇內循環 |
| 無 penalty | `S/nemochonk_kind.py:55-59,524-541` 拒絕 repetition/frequency/presence（HTTP 400） | 官方卡：不用 penalty | ✅ |
| greedy 預設 | `S/server_parts/http_api.py:735` `GREEDY_FOR_DRAFTS` 只含 `qwen35moe`，Nano 無 sampling 時用卡的 T 1.0 | 同官方 | ✅（前提：F-S1 未觸發） |

### 2.2 引擎層（LIVE）

```cpp
// M/nc_engine.mm:4434
struct SamplerCfg { double temperature = 0.0, top_p = 1.0, min_p = 0.005; int top_k = 0; uint64_t seed = 42; };
// M/nc_engine.mm:4452 sample_token：temperature<=0 → argmax；否則
const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;   // 部分排序取前 2048
p[i] = exp((lg[idx[i]] - lmax) / T);                                    // double
if (p[i] / p[0] < c.min_p) keep = i;                                    // min_p 相對最大機率，溫度之後
// 之後 top_p，再以 xorshift 均勻亂數做逆 CDF
```

| 發現 | 數學 / 影響 | 判定 |
|---|---|---|
| 順序 temperature → min_p → top_p | 與 vLLM V1（先溫度、再 min_p、再 top-k/top-p）相同；T=1 時順序無關 | ✅ |
| **F-S3 候選上限 2048** | top_k=0 時只看前 2048 名。min_p=0.005 下，若 p_max 很小（高熵位置），門檻 0.005·p_max 以上的字可能超過 2048 個，第 2049 名以後被截掉，分布變尖。可截掉的質量上界：Σ_{r>2048} p_r·𝟙[p_r ≥ 0.005·p_max]。中文詩歌創作的高熵位置最可能遇到 | ⚠️ 理論，量級未量測；方向是降低多樣性 |
| 每槽獨立 SamplerCfg 與 Rng | `M/nc_engine.mm:5330` 每槽跑自己的 `run_serve_protocol`；`M/nc_slot_rid.hpp:81` 驗證 GEN 鍵 | ✅ 無跨槽混用 |

## 3. DMTP draft / verify / rollback

| 發現 | 證據 | 判定 |
|---|---|---|
| DMTP 只在 greedy 啟用 | `M/nc_engine.mm:4797` `greedy = sc.temperature <= 0.0`；`:4801` `use_spec = … && greedy && …` | ✅ 預設 T 1.0 的請求**完全不走 DMTP**，DMTP 不可能扭曲其分布 |
| greedy 時 verify 為逐 token argmax 比對，接受的輸出等於純 greedy | R0 01_SOURCE_AUDIT；GDP 每步狀態寫 `rhist/chist` 供回滾（`M/nc_kernels.metal:2627-2636`） | ✅ |
| DMTP5 為 Strata 自行把官方 depth 3 延伸到 5（01_PUBLIC_RESEARCH） | 只影響速度與 greedy 路徑 | ⚠️ 與品質無關 |
| Q8 head cohort（跨槽共用 lm_head 計算）只收 greedy | `M/nc_engine.mm:4806` `eligible(*l, greedy && …)` | ✅ 取樣請求不經 cohort |

結論：若 Hermes 不送 `temperature: 0`，DMTP 與 cohort 對該請求是零影響。若 Hermes 送 0（greedy），長篇創作本身就是 greedy 最容易循環的情境（見 03）。

## 4. KV：Q4_0、Q8_0、FQ8_0

```metal
// M/nc_dsa_q4_msl.hpp:8-31（NC_DSA_Q8，LIVE）
float x=float(half(src[tid])); float a=simd_max(abs(x)); float d=a*(1.0f/127.0f);
int q=clamp(int(rint(x*id)),-127,127);           // 32 值一組，FP16 scale，272 B/row
```

靜態數值模型（`tools/kv_err.py`，`evidence/kv_err.txt`，D=256、scale 1/16）：

| 格式 | 高斯 K 相對 RMS 誤差 | t₃ 重尾 | 注意力 logit 誤差 / logit 標準差 |
|---|---|---|---|
| Q4_0（R0 前現役） | 8.6% | 12.7% | 8.6% / 12.7% |
| **Q8_0（LIVE）** | **0.54%** | **0.86%** | **0.54% / 0.86%** |
| 官方 FP8 E4M3、每 128 一組 2 的冪 scale | 2.65% | 2.61% | 2.65% / 2.61% |

判定：✅ **Q8_0 KV 的誤差約為官方 FP8 KV 的 1/5**。Q8_0 下仍退化，數學上排除「KV 精度」為主因。Q4_0 比官方粗約 3–5 倍，屬於次要加重因素。Indexer key 保持 FP16（官方為 FP8），比官方更精確。

## 5. MXFP4 解碼、scale、matmul、累加

R0 已核：E2M1 表、UE8M0 scale、GGML block 32 與 GGML 參考一致；執行期 MSL 以 SHA `9acd8665…` 釘選。capy-flash 以官方 vLLM 為參考的 KLD 0.0025 / Top-1 98.4%，證明 MXFP4 本身可以很接近官方。判定 ✅（Strata 自己對官方 vLLM 的 KLD 仍未量測，列 P1-2）。

## 6. Attention、位置、mask、window、chunked prefill

| 項目 | 證據 | 判定 |
|---|---|---|
| DSA：NoPE、16 Q 共用 1 KV、D 256、scale 1/16、無 sink | R0 01_SOURCE_AUDIT；CAPY §DSA | ✅ |
| Indexer top-2048、t+1 ≤ 2048 時全看、同分取低位置 | R0 | ✅ |
| 文字模型無 RoPE，256K 不改變計算（maxctx 只決定 buffer 大小） | R0 | ✅ 「4×256K 改壞品質」不成立 |
| **GDP（32 層）** | `M/nc_kernels.metal:2530` `nc_gdp_step` 逐項對 CAPY §Gated DeltaProduct：conv4+SiLU（taps t−3..t）、k̂/q̂ L2 正規化 eps 1e-6、q 乘 128^−½=0.08838834764831845、β_j=σ(b)、g=−exp(A_log)·softplus(a+dt_bias)（threshold 20）、先 decay 一次再三個 delta 子步、o=S·q̂、o⊙SiLU(z) 後 64 組 RMS（eps 1e-5）× output_norm。投影版面 q 0..3071、k 3072+h·384、v 12288+h·192、z 16896+h·64、a 18432+h、b 18456+h·3，總寬 18528 | ✅ 一致。Strata 保持 FP32，官方 conv 輸出取 BF16（Strata 更精確） |
| chunked prefill | 上游 #10524 長 prefill 損壞已於 0.1.88 修正；Metal 是否受影響未確認 | ❓ 列 P1 以 golden 對照驗證 |

## 7. MoE routing、normalization、residual、logits

| 項目 | 證據 | 判定 |
|---|---|---|
| 路由（全部 4 個 kernel） | `nc_route`（`M/nc_kernels.metal:1580`）、`nc_route2_dedup`（2849）、`nc_route2`（3053）、`nc_route2_norot`（3106）：σ(logit)、bias 只用於挑選、權重 = σ/Σσ × rscale；`M/nc_engine.mm:2643,2659,2669` rscale = 3.16 | ✅ |
| `NC_FIXEXP` 除錯開關 | `M/nc_engine.mm:351` 預設 0；設了會強制專家 0..9（註解寫明輸出錯誤） | ⚠️ 現役環境變數需確認未設（P2） |
| Wide residual（3 條 FP32 流） | `nc_wide_read_rms`（989）、`nc_wide_write`（1014）：g=1−0.1σ(−κ)、w=2σ(ω)、讀權重 σ(ρ) 不正規化 | ✅ |
| lm_head | GGUF 為 Q8_0（官方 BF16）；Q8_0 相對誤差約 0.5% | ⚠️ 影響小，含在 P1-2 KLD 量測 |

## 8. 四路 batching、共享權重、隔離

| 項目 | 證據 | 判定 |
|---|---|---|
| 一份權重、每槽獨立 Engine（KV、GDP 狀態、LOGITS） | `M/nc_engine.mm:5179` `run_multi_rid`：`make_execution_slot`、`audit_execution_slot` 兩兩互查、`weight_owner==&owner`、slot 無自己的 map | ✅ |
| 取樣路徑 | 每槽自己的 `eng.run(1,…)` 與 `eng.LOGITS`；cohort 只收 greedy | ✅ |
| 上游 #11118（Metal 多槽 loop） | 該 issue 為 Qwen3.8-Flash-Next 引擎（WIDE FUSED SPECULATIVE），非 nemochonk；回報者自行關閉、無修正 | ✅ 與 Nano 引擎無直接關係 |
| 前綴重用 | 需完全相同才重用，否則整個 reset（R0） | ✅ 無部分重用風險 |

## 9. Hermes API 參數 vs 官方

| 項目 | 公開 Hermes（HERMES） | 官方 Nano 要求 | 現役 |
|---|---|---|---|
| temperature | `agent/transports/chat_completions.py:335-339`：只有 profile 或呼叫端有給才送 | 1.0（由 Strata 卡補上） | ❓ 使用者 Hermes 設定未讀 |
| top_p / min_p / seed | 公開版不主動送 | top_p 1.0、min_p 0.005；seed 不要求 | ❓ |
| reasoning_effort | 依 provider profile | low/high/max | ❓ 若送 none 即觸發 §1 非官方模式 |
| reasoning 回傳 | 對不讀 reasoning 的路由剝除 | 由 client 決定 | 單次生成不受影響 |

## 10. Qwen4 路徑（對照）

| 發現 | 證據 | 判定 |
|---|---|---|
| 採樣卡 = Qwen 官方建議 | `S/server_parts/http_api.py:695-696`（qwen4exp_q4_lite：thinking 1.0/0.95/20；non-thinking 0.7/0.8/20 + presence 1.5） | ✅ |
| **F-Q1 Metal 取樣順序為 llama.cpp 式，溫度最後** | `QM/kernels/sample.metal:63` 註明 bias→penalty→top_k→top_p→min_p→temperature；`:182-200` top_p 用 T=1 的機率算 | ⚠️ T=1（thinking）無差；non-thinking T=0.7 時 top_p 0.8 會比官方（先溫度再 top_p）留下更多候選，分布略寬 |
| 候選上限 64 | `QM/src/engine/window.cpp:5895` | ✅ 卡的 top_k 20 不受影響 |
| float 累加 | `QM/kernels/sample.metal:67` 註明 Metal 無 double | ⚠️ 可忽略 |
| **F-Q2 量化保真度** | UD-IQ4_XS：KLD 0.0532、Top-1 91.8%（Unsloth 自測）；同站 Nano 4-bit 0.0016 / 98.3% | ❌ 隱性缺陷：Qwen4 現役量化本身偏離參考約 20–30 倍 |
| 引擎無關的循環 | HF #132（BF16 vLLM 與 oMLX 都重現）、HF #179（在 Strata 上 Q8_0 與 pack 同率）、QwenLM #34 | ❌ 模型原生傾向；官方解法為 presence_penalty |
| Qwen4 預設 seed | 未查到 Metal 引擎無 seed 時的行為 | ❓ |
