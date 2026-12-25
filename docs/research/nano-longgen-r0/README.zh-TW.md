# Nano MXFP4 長程生成品質退化研究 R0

分支 `research/nano-longgen-quality-r0-20261225`，基於 `research/nano-mxfp4-p4-20261225 @a8446f2`（今日最新的 MXFP4 Metal 引擎）。
本輪在雲端完成：原始碼審查、官方參考與社群驗收方法研究、可重現的測試工具與腳本（含單元測試）、兩個預設關閉的研究選項。**沒有在 Mac 或 UL7 執行任何東西；沒有改 main、沒有碰 8080、沒有下載或修改權重。** 所有涉及模型實際輸出的結論都還是 NOT_VERIFIED，等 E0～E9 實測。

## 一、目前能說的（附證據等級）
| 項目 | 結論 | 等級 |
|---|---|---|
| RoPE／位置編碼 | 文字模型是 NoPE，沒有 RoPE 可設錯；與官方規格一致 | STATIC（01 S1、02 C） |
| 256K 設定是否改變運算 | ctx 只決定緩衝區大小與排列；≤256K 時所有影響計算的參數都相同，預測 16K～256K logits 逐位元相同 | STATIC，待 E1C |
| 2048 token 的 DSA 稀疏切換、平手取最早位置 | 與官方實作相同，屬模型原生行為 | STATIC（02 C） |
| 現役 KV | Q4_0，比官方原生 FP8 更粗；長文影響沒有任何引擎量過 | STATIC＋既有紀錄，待 E1L／E1Q |
| MXFP4 專家解碼 | 與 GGML／官方格式一致，既有 CPU 對照逐位元相同 | STATIC＋EXISTING |
| 採樣 | 未指定時套官方建議（T 1.0、top_p 1.0、min_p 0.005）；懲罰會被拒絕而不是默默忽略 | STATIC |
| 推理模式 | Strata 多接受 `none`（空思考預填），官方不允許關閉思考 | STATIC，Hermes 是否用到待 E0 |
| Hermes-UL7 用的模型與設定 | 未知 | NOT_VERIFIED（E0） |
| Strata 與官方 vLLM 的數值差距 | 驗收工具已就緒並在合成資料上驗證；實際分數未量 | NOT_VERIFIED（E1Q） |

## 二、原生運算正確性驗收（依 capy-flash／Basalt 方法）
capy-flash 的 KLD 0.0025／Top-1 98.4% 是 Basalt quality suite：以 Mistral 官方 vLLM（BF16 activations、BF16 KV）產生的 417 段對話、491,059 個 assistant 位置為參考，受測引擎 teacher-forcing 同一串 token 後比對（02 A）。本分支 `tools/strata_quality_bridge.py` 讓 Strata 直接接上**未修改的 Basalt `score.py`**。門檻：KLD ≤ 0.0065 且 Top-1 ≥ 97.2%（Basalt 等級）為引擎正常；KV 各格式用配對 A/B 比較。

## 三、三類歸因怎麼分
判定規則見 04 開頭表格。簡述：引擎缺陷看 E1Q、E1C、E6、E7；配置缺陷看 Q4 KV、trunk 權重位元數、採樣、推理模式、Hermes 歷史處理在配對比較中的效果；兩者都排除後仍循環，才歸模型原生並交 WeightLab。

## 四、檔案
- `01_SOURCE_AUDIT` 原始碼審查；`02_REFERENCE_AND_COMMUNITY` 官方規格對照、capy-flash／Basalt 方法、社群回報；`03_TEST_MATRIX` E0～E9；`04_FIX_PLAN` 條件式改善方案與回歸測試；`05_RUNBOOK` Hermes／小豆的實機步驟。
- `tools/`：`ul7_probe.py`（UL7 唯讀探查）、`mac_preflight.sh`（8080 唯讀現況）、`mac_guard.sh`＋`mac_sweep.sh`（隔離研究行程與記憶體保護；golden／trace／dmtp／quality 四種模式）、`gguf_meta.py`（只讀 GGUF 檔頭）、`strata_quality_bridge.py`（接 Basalt 評分器）、`golden_io.py`／`make_golden_input.py`／`golden_compare.py`（logits、Top-K、熵、KL、首差位置）、`trace_diff.py`（逐層首差）、`run_longgen.py`＋`longgen_eval.py`（長篇生成與分段指標）、`concurrency_check.py`（單請求 vs 四路並行）。
- `prompts/`：萬字長歌行、十章小說、十節技術報告、十部分程式；`configs_r0.json`：採樣組合。
- `tests/`：12 項，雲端全部通過（`evidence/cloud-tests.txt`），只驗證工具本身。
- 引擎研究選項（預設關閉，未指定時行為與 a8446f2 相同；**雲端無法編譯 Metal，UNBUILT**）：`--kv fq8_0`（Q8_0 數值、FP16 儲存，用來量 INT8 KV 的品質效果）、`NC_GOLDEN_TEACHER_K=256`（golden 模式輸出參考 256 個 id 的 logits，給 E1Q 用）。

## 五、服務中斷
本輪不需要中斷 8080。E1～E4、E6 是另起的短命研究行程，由記憶體閘門決定能否與 8080 共存；若閘門長期不通過（例如可用記憶體不足 24 GiB），才需要另外申請一段停機時段，屆時會先向你提出。
