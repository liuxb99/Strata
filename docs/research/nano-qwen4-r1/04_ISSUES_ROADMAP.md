# 04 P0–P3 清單與修復路線圖

R1 只做文件，**沒有修改任何引擎或 serve 程式碼**。下列修正都是計畫，實作與部署需使用者另行同意。所有項目都不改權重、不減槽、不降 context，四路 256K 保持不變。

證據等級：[源碼證實] / [數學] / [高信心推測] / [未確認]。

## P0（先做，風險最低、可能收益最大）

| ID | 項目 | 證據 | 修法 | 迴歸測試 | 影響 8080 |
|---|---|---|---|---|---|
| P0-1 | 只讀稽核現役設定：設定檔 `arch`、模型檔名、`sampling` 區塊、`POST /settings` 共用值、`reasoning_effort`、環境變數 `NC_FIXEXP`、`opencc`；Hermes 實際送出的 temperature / top_p / min_p / seed / reasoning_effort / max_tokens，長篇是一次請求還是分篇多次請求，Hermes 是否觸發 context 壓縮；server 日誌中的「thinking limited / capped」「reasoning not restored」「inferred model family」；`GET /v1/models` 回報的模型名；GGUF 張量清單是否含 `ffn_routed_norm.weight` | F-S1、F-S2、F-S4、F-S5、F-E1 的觸發條件 [未確認] | 用 R0 已推上的 `ul7_probe.py`、`mac_preflight.sh`、`gguf_meta.py`（只讀）；或請 小豆／Hermes 貼出遮蔽金鑰後的設定與日誌 | 無 | 無（只讀） |
| P0-2 | **F-S1** Nano 缺 `arch` 時吃到 Qwen 採樣卡，且啟動訊息照印 Nano 的卡 | `S/server.py:12450`、`:12464`；`S/server.py:11822`；`S/nemochonk_kind.py:73-80` [源碼證實] | `svc.nemochonk` 為真時 `model_arch` 強制為 `nemochonk`；啟動訊息改印實際套用的卡 | 新增 E2E：設定檔無 `arch`、exe 為 nemochonk、模型檔名不含 nemochonk → GEN 鍵必須是 `temperature=1.0 min_p=0.005`，不得出現 `top_p=0.95`、`top_k=20` | 需重啟 serve 才生效（另請同意） |
| P0-3 | **F-S2** 未給 seed 時每個 GEN 固定 seed 42 | `S/server.py:1819-1820`；`M/nc_engine.mm:4434,5147` [源碼證實]；其他 Strata 引擎用 random_device | **每個 GEN pass**（含 thinking 收尾後的續寫）在未給 seed 時產生新亂數 seed，值須在 `M/nc_slot_rid.hpp:100` `parse_rid` 接受的範圍；seed=-1 也隨機化；把實際 seed 寫進日誌以便重現；明給的 seed 原樣傳遞 | 單元測試：兩個無 seed GEN 的 seed 不同；收尾續寫的 GEN 換新 seed；`--serve-slots 4` 下合法；更新 `S/test_nemochonk_serve_e2e.py:186` 的斷言 | 需重啟 serve |
| P0-4 | **F-E1** latent norm 找不到時靜默用全 1 | `M/nc_engine.mm:740-742,2144-2145,2284-2285` [源碼證實，觸發未確認] | 先以 P0-1 確認張量名；若缺，改成載入時報錯拒絕啟動，並修正名稱對應 | 單元測試：缺該張量的假 GGUF 必須拒絕載入 | 只有修程式時需重啟 |

## P1（驗收與分離「模型原生」和「Strata」）

| ID | 項目 | 證據 | 做法 | 影響 8080 |
|---|---|---|---|---|
| P1-1 | `reasoning_effort: none` 的空 `[THINK][/THINK]` 預填未對真實模型核對 | `S/nemochonk_dialect.py:514-515` [源碼證實] | 在 P1-2 中加入 none 對 low 的對照；未驗證前不建議 Hermes 用 none | 不碰 8080 |
| P1-5 | 長篇請求是否保留 F-S4（補回歷史 thinking）與 F-S5（answer_room 收尾） | 02 §1、§2.1 [源碼證實] | 由使用者決定：長篇創作時可關 answer_room 或給足 max_tokens；可為分篇寫作停用 thinking 補回 | 需重啟 serve |
| P1-2 | Strata Nano 對官方 vLLM 的 KLD / Top-1 驗收（basalt-quality-v2） | R0 E1Q★ 已備工具 `strata_quality_bridge.py` | 依 R0 05_RUNBOOK 執行；目標接近 capy-flash 0.0025 / 98.4% | 需推理（另請同意，可用隔離實例，不碰 8080） |
| P1-3 | 用官方參考對 Strata 實際寫出的長歌行做 teacher-forced 逐 token 對數機率比對 | 分離「Strata 算出的分布」與「官方分布」 | 把現役輸出文字送入官方 vLLM / Mistral API（只算 logprob，不生成）；比較循環起點附近的分布 | 不碰 8080 |
| P1-4 | 長篇生成策略（不改引擎） | 03 §3.3(a) [數學] | 先產大綱與每篇的意象清單；逐篇生成，每篇帶「已用過的起句與意象」禁用清單；每篇不同 seed（P0-3 之後自動） | 無 |

## P2

| ID | 項目 | 證據 | 修法 |
|---|---|---|---|
| P2-1 | 取樣候選上限 2048（只在 p_max < 0.098 時可能截） | `M/nc_engine.mm:4461-4476` [數學，量級未量測] | top_k 為 0 時，若第 2048 名仍高於 min_p 門檻，擴充到完整排序或 4096 |
| P2-2 | `NC_FIXEXP` 除錯開關可在 serve 模式生效 | `M/nc_engine.mm:351` [源碼證實] | serve 模式下設了就拒絕啟動 |
| P2-3 | reasoning_effort 預設 high vs 官方 fork low 的矛盾 | 01_PUBLIC_RESEARCH [公開資料] | 由使用者決定；長篇創作可試 low 以節省 thinking 長度 |
| P2-4 | Qwen4 Metal 取樣順序（溫度最後） | `QM/kernels/sample.metal:63,182-200` [源碼證實] | non-thinking T 0.7 時提供「先溫度」選項 |
| P2-5 | 可選的 DRY 類序列重複抑制（opt-in，預設關） | 官方卡禁止 repetition penalty（會壓壞結構 token） | 只對長度 ≥ N 的重複序列施加，排除控制 token 與標點；須先在 P1-3 證明模型原生循環後才考慮 |

## P3

| ID | 項目 |
|---|---|
| P3-1 | Nano 不再以 Q4_0 KV 為預設（現役已改 Q8_0，+2 GiB 已在 85 GiB 上限內） |
| P3-2 | 查 Qwen4 Metal 引擎無 seed 時的預設 |
| P3-3 | OpenCC 與 reasoning 歷史的行為寫入文件 |
| P3-4 | Hermes 端的取樣設定寫成範本，Nano 與 Qwen4 各一份 |
| P3-5 | Nano 停止條件只有 `</s>`；考慮與 capy 前端一致，遇開啟新回合的控制 token 也停止 |
| P3-6 | 上游 #11118 正文人工核對 |

## 路線圖

| 階段 | 內容 | 需要誰 | 需要使用者同意 |
|---|---|---|---|
| A | P0-1 只讀稽核 | 小豆（Mac）、Hermes（UL7） | 否（只讀） |
| B | P0-2、P0-3、P0-4、P2-2 在研究分支實作與單元測試 | Claude | 實作：是（R1 規定不改引擎/serve）；部署：是（需重啟 8080） |
| C | P1-2、P1-3 驗收 | 小豆 + 隔離實例 | 是（推理） |
| D | P1-4 長篇策略、P2-5 視 C 的結果 | Hermes + Claude | 是 |

成功標準：P0-2/P0-3 部署後，以相同長篇任務重跑（P1-4 策略與否各一）；P1-2 KLD 接近官方；P1-3 在循環起點 Strata 與官方的分布差距不大於整體平均。若 P1-3 顯示官方同樣偏向重複，即確認為模型原生，改以 P1-4／P2-5 處理，或交 WeightLab。
