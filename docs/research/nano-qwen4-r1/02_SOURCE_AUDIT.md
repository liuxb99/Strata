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
| reasoning_effort 預設 | `S/nemochonk_kind.py:95` `default_effort`：設定檔的值，否則 high | model card 寫 high；官方 vLLM fork README 寫 low（兩者矛盾，見 01_PUBLIC_RESEARCH） | ⚠️ |
| `reasoning_effort: none` | Strata 接受 none/off：略過 `[MODEL_SETTINGS]` 並預填空的 `[THINK][/THINK]`（R0 01_SOURCE_AUDIT）。Strata 自己的註解寫 tekken.json 以省略區塊接受 none（`strata_control/nemochonk_family.py:190`、`S/nemochonk_dialect.py:513`），但空 `[THINK][/THINK]` 預填「尚未對真實模型核對」（`S/nemochonk_dialect.py:514-515`） | model card 寫 thinking 不可關；capy-flash 自己的 server 把 none/off/minimal/low 對應為 low（CAPY 576-580，這是 capy-flash 的行為，不是 Mistral 官方 server） | ⚠️ 未經驗證的模式（reviewer 修正：原稿誤把 capy-flash 的對應寫成官方） |
| **F-S4 歷史 reasoning 由 server 自動補回** | `S/server.py:7858-7896` `_remember_reasoning` / `_restore_reasoning`：client 丟掉某個 assistant 回合的 thinking 時，server 用答案文字比對，把自己當初寫的 thinking 補回去（最多記 4096 個答案）；`terminal/data/nemochonk-chat_template.jinja:42-45` 把它渲染成 `[THINK]…[/THINK]` | v15 assistant 為 `([THINK]…[/THINK])text`；是否保留由 client 決定 | ❌ 與 client 意圖不同：HERMES 的 `strip_reasoning` 被 server 抵銷。分篇多輪寫作時，每一篇的規劃與 thinking 都回到 context，會加重模板自我強化並拉長 context（與公開的 omlx #6990 同型）。**原稿寫「只有 client 回傳才保留」是錯的，由 reviewer 指出並經核實** |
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
| **F-S1 無 `arch` 時 Nano 吃到 Qwen 的採樣卡** | `model_arch` 只看 `cfg["arch"]`（`S/server.py:12450`），缺省為 `qwen4exp`；引擎身分則來自執行檔名（`S/server.py:1043`、`:5863`）。`_autocorrect_shape_config`（`S/server.py:11784-11836`，nemochonk 分支 11822）只看第一個 `--native`/`--model` 值的檔名是否含 `nemochonk`；用 `--pack` 指定模型（引擎接受，`S/server.py:1051`）或檔名不含 nemochonk 都不會補。strata_control 產生的設定一定帶 `"arch": "nemochonk"`（`strata_control/nemochonk_family.py:1137`），所以只有手寫設定會觸發。`S/server.py:12464` 的啟動訊息**一律**印 Nano 的卡。E2E 測試全部帶 `arch`（`S/test_nemochonk_serve_e2e.py:127`） | 觸發時 thinking 請求（effort high/low/max）：T 1.0、**top_p 0.95**、**top_k 20**，min_p 仍是引擎預設 0.005（GEN 未帶 min_p，`M/nc_engine.mm:4434`）。effort none 時 thinking 為假，套用 instruct 卡：**T 0.7、top_p 0.8、top_k 20**，其 presence_penalty 1.5 被 nemochonk 的 `sampling_keys`（`S/server.py:1802-1826`）靜默丟掉。官方 fork README 明言 top_p 0.95 會提高 endless generation 機率。**低成本只讀檢查**：設定無 `model_name` 時 `GET /v1/models` 會回 `qwen3.8-flash-next`（`S/server_parts/http_api.py:765`，同一個缺省） | ❌ 原始碼已證實的條件式缺陷；**現役是否觸發未確認**（reviewer 修正：原稿誤寫「無 min_p」） |
| **F-S2 未給 seed 時每個 GEN 都用 seed 42** | `S/server.py:1819-1820` nemochonk 分支只在 `seed > 0` 時送 `seed=`（seed=-1 不像一般路徑 `S/server.py:1866-1867` 那樣隨機化）；引擎 `M/nc_engine.mm:4434` `SamplerCfg::seed = 42`；`M/nc_engine.mm:5147` 每個 GEN `Rng rng(sc.seed)` 重新起算；E2E 測試甚至斷言 GEN 不帶 seed（`S/test_nemochonk_serve_e2e.py:186`）。其他 Strata 引擎無 seed 時用 random_device（`engine/src/q4lite/q4_serve.hpp:418`、`engine/src/ling32/ling32_serve.hpp:324`、`engine/src/split/src/session.cpp:429`），Nano Metal 是例外 | 確定的後果：(1) 相同提示必得相同輸出，重試或重新生成沒有用；(2) 四槽同時的無 seed 請求共用同一條亂數序列；(3) 每次 thinking 收尾或續寫都是新的 GEN，從 u₁ 重來。玩具模擬（`tools/seed_corr.py`）顯示共用序列會提高「同名次」選擇的相關，但倍數取決於分布多平（reviewer 測 p_max 0.18 時約 4.8 倍、0.60 時 1.9 倍、0.83 時 1.3 倍），且「同名次」不等於「同字」，不同主題的位置也因 thinking 長度不同而對不齊 | ❌ 確定缺陷；對「跨主題模板相似」的貢獻量未知（reviewer 修正：原稿的「約 5 倍」與位置對齊論證過強） |
| 無 penalty | `S/nemochonk_kind.py:55-59,524-541` 拒絕 repetition/frequency/presence（HTTP 400） | 官方卡：不用 penalty | ✅ |
| **F-S5 thinking 被 server 提前收尾（answer_room）** | `S/server.py:8034-8052`；預設開（`S/server.py:12495`）；`S/server_parts/base.py:98,101`；收尾字串 `S/nemochonk_dialect.py:36` | client 送 max_tokens ≥ 1024 且無 thinking 預算時，thinking 上限為 max_tokens − max(512, max_tokens/4)。到上限時 server 注入英文句「I have thought about this long enough; time to give my answer.」加 `[/THINK]`，以新的 GEN 繼續，因此亂數序列也從 u₁ 重來（F-S2）。一篇 10,000 字中文約需 7–13K token；max_tokens 不夠時規劃被截斷或答案空間不足 | ❌ 非官方行為；對長篇的影響取決於 Hermes 的 max_tokens（未知）。原稿漏審，reviewer 補 |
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
| 候選上限的界 | min_p 0.005 下最多 200/p_max 個字能過門檻，所以只有 p_max < 200/2048 ≈ 0.098 時才可能被截 | 數學（reviewer 補） |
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

判定：⚠️ 在獨立同分布的資料上，**Q8_0 的 RMS 誤差比官方 FP8 低 3–5 倍**（高斯 1/5、t₃ 約 1/3）；表中 logit 欄在隨機 q 下只是相對 RMS 的重述。真實 K 常有少數極大通道：reviewer 的反例（4 個通道 ×50，q 不對齊這些通道）得到 Q8_0 logit 誤差 8.1%、FP8 2.7%，雖然 Q8_0 的相對 RMS 仍較小。所以結論是「**KV 未被證明是原因**」，不是「數學上排除」。需以一次 prefill 的真實 K/V 統計，或 P1-2 以 fp16 對 q8_0 KV 定論。使用者事實也只是每種 KV 各一次、題目不同。Q4_0 在各情境都明顯較粗。Indexer key 為 FP16（官方 FP8）：精度較高不等於與官方的 top-2048 選擇相同（FP8 捨入與同分會改變入選集合），判 ⚠️，納入 P1-2。

## 5. MXFP4 解碼、scale、matmul、累加

R0 已核：E2M1 表、UE8M0 scale、GGML block 32 與 GGML 參考一致；執行期 MSL 以 SHA `9acd8665…` 釘選。capy-flash 以官方 vLLM 為參考的 KLD 0.0025 / Top-1 98.4%，證明 MXFP4 本身可以很接近官方。判定 ✅（Strata 自己對官方 vLLM 的 KLD 仍未量測，列 P1-2）。

## 6. Attention、位置、mask、window、chunked prefill

| 項目 | 證據 | 判定 |
|---|---|---|
| DSA：NoPE、16 Q 共用 1 KV、D 256、scale 1/16、無 sink | R0 01_SOURCE_AUDIT；CAPY §DSA | ✅ |
| Indexer top-2048、t+1 ≤ 2048 時全看、同分取低位置 | R0 | ✅ |
| 文字模型無 RoPE，256K 不改變計算（maxctx 只決定 buffer 大小） | R0 | ✅ 「4×256K 改壞品質」不成立 |
| **GDP（32 層）** | `M/nc_kernels.metal:2530` `nc_gdp_step` 逐項對 CAPY §Gated DeltaProduct：conv4+SiLU（taps t−3..t）、k̂/q̂ L2 正規化 eps 1e-6、q 乘 128^−½=0.08838834764831845、β_j=σ(b)、g=−exp(A_log)·softplus(a+dt_bias)（threshold 20）、先 decay 一次再三個 delta 子步、o=S·q̂、o⊙SiLU(z) 後 64 組 RMS（eps 1e-5）× output_norm。投影版面 q 0..3071、k 3072+h·384、v 12288+h·192、z 16896+h·64、a 18432+h、b 18456+h·3，總寬 18528 | ✅ 一致。Strata 保持 FP32，官方 conv 輸出取 BF16（Strata 更精確） |
| Prefill 路徑 | reviewer 核對 `nc_gdp_conv/prep/scan/scan8/post`（`M/nc_kernels.metal:1165-1373`）與 `nc_gdp_step` 數學相同（卷積 taps 跨 chunk 延續、eps、q 縮放、β、decay、RMS）；DSA prefill 用同一組 scores/topk kernel；取樣 decode 迴圈（`M/nc_engine.mm:5145-5161`）只是 `eng.run(1)` 加 `sample_token` | ✅ 靜態一致。GGUF 載入時的轉換（`M/nc_engine.mm:677` 的 ssm_a 正負號判斷、conv 重排）兩輪都未審 |
| chunked prefill（上游 #10524） | 長 prefill 損壞已於 0.1.88 修正；Metal 是否受影響未確認 | ❓ 列 P1 以 golden 對照驗證 |

## 7. MoE routing、normalization、residual、logits

| 項目 | 證據 | 判定 |
|---|---|---|
| 路由（全部 5 個 kernel） | `nc_route`（`M/nc_kernels.metal:1580`）、`nc_route2_dedup`（2849）、`nc_route2_dedup_xsv8`（2945，`M/nc_engine.mm:2638` 派送）、`nc_route2`（3053）、`nc_route2_norot`（3106）：σ(logit)、bias 只用於挑選、權重 = σ/Σσ × rscale；`M/nc_engine.mm:2025,2643,2659,2669` rscale = 3.16 | ✅ |
| **F-E1 latent norm 權重可能靜默變成全 1** | 官方：`routed = up·rms(P, latent_norm)`。GGUF 只有找到 `ffn_routed_norm.weight` 才綁定（`M/nc_engine.mm:740-742`）；找不到時改用 `ONES768`（`M/nc_engine.mm:2144-2145`，fused 路徑 2284-2285），不報錯 | ❓ 若現役 MXFP4_MOE GGUF 的張量名稱不同，訓練好的 latent norm 權重會被丟掉，輸出仍流暢但品質下降。以 R0 `gguf_meta.py` 只讀列出張量名即可確認（P0-1）。原稿漏審，reviewer 補 |
| `NC_FIXEXP` 除錯開關 | `M/nc_engine.mm:351` 預設 0；設了會強制專家 0..9（註解寫明輸出錯誤） | ⚠️ 現役環境變數需確認未設（P2） |
| Wide residual（3 條 FP32 流） | `nc_wide_read_rms`（989）、`nc_wide_write`（1014）、融合版 `nc_wide_write4/4d`（3601、3627）：g=1−0.1σ(−κ)、w=2σ(ω)、讀權重 σ(ρ) 不正規化 | ✅ |
| lm_head | GGUF 為 Q8_0（官方 BF16）；Q8_0 相對誤差約 0.5% | ⚠️ 影響小，含在 P1-2 KLD 量測 |

## 8. 四路 batching、共享權重、隔離

| 項目 | 證據 | 判定 |
|---|---|---|
| 一份權重、每槽獨立 Engine（KV、GDP 狀態、LOGITS） | `M/nc_engine.mm:5179` `run_multi_rid`：`make_execution_slot`、`audit_execution_slot` 兩兩互查、`weight_owner==&owner`、slot 無自己的 map | ✅ |
| 取樣路徑 | 每槽自己的 `eng.run(1,…)` 與 `eng.LOGITS`；cohort 只收 greedy | ✅ |
| 上游 #11118（Metal 0.1.90/0.1.91 多槽 loop） | 01_PUBLIC_RESEARCH 標記正文未讀（[T]）。本輪另讀到的摘要指向 Qwen Flash-Next 引擎，但未在本文件留下可重現的引用 | ❓ **未確認**（reviewer 指出原稿前後矛盾）。四槽只能說「靜態未發現共享可變狀態」，未經執行期驗證（R0 E7 仍待做） |
| 停止條件 | Nano 只以 `</s>` 結束（`S/server.py:5865`、`S/nemochonk_kind.py:43`）；capy-flash 前端遇到開啟新回合的控制 token（如 `[INST]`）也結束 | ⚠️ 與官方 issue #41「續寫使用者句子」有關，對單篇長文影響小 |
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
