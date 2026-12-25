# 05 獨立 reviewer 重審結果與處理

Reviewer 為獨立的 Claude 子代理，只拿到本目錄、原始碼與參考資料，被要求不假設原稿正確。只讀，未推理、未下載權重、未推送。它重現了 `tools/` 兩支腳本的輸出。原稿 commit `baf91ec`，修訂見本 commit。

主研究者已逐一回到原始碼核實下列標「已核實」的項目。

| # | 嚴重度 | 意見 | 處理 |
|---|---|---|---|
| 1 | 重大 | F-S1 觸發時 min_p 仍為引擎預設 0.005，非「無 min_p」；effort none 時套用 instruct 卡 T 0.7 / top_p 0.8 / top_k 20 | 已核實，02、03、README 更正 |
| 2 | 次要 | F-S1 條件：只看第一個 `--native`/`--model`，`--pack` 不補；strata_control 產生的設定一定帶 arch；`GET /v1/models` 可只讀檢查；身分來源應引 `server.py:1043,5863` | 已採納 |
| 3 | 重大 | 漏審 answer_room：thinking 上限 max_tokens − max(512, max_tokens/4)，注入英文收尾句，新 GEN 亂數重來 | 已核實（`server.py:8034-8052,12495`、`base.py:98,101`、`nemochonk_dialect.py:36`），新增 F-S5 |
| 4 | 重大 | 「只有 client 回傳才保留歷史 thinking」是錯的：server 會自動補回 | 已核實（`server.py:7858-7896`、模板 42-45），新增 F-S4 |
| 5 | 重大 | KV「數學上排除」過強；t₃ 只有約 1/3；有極大通道時 Q8_0 logit 誤差可能大於 FP8 | 已採納，改為「未被證明是原因」，列定論方法 |
| 6 | 重大 | seed 的「5 倍」與位置對齊論證過強；應改寫成確定後果；其他 Strata 引擎無 seed 時隨機；seed=-1 被忽略；P0-3 應每個 GEN 隨機 | 已採納 |
| 7 | 重大 | #11118 正文未讀卻標 [源碼證實] 排除 | 已採納，改列未確認；四槽改為「靜態未發現」 |
| 8 | 重大 | 漏列 `nc_route2_dedup_xsv8`；latent norm 找不到時靜默用全 1 | 已核實（`nc_engine.mm:740-742,2144-2145`），新增 F-E1 與 P0-4；xsv8 經 reviewer 檢查一致 |
| 9 | 重大 | 「主因為模型原生」證據不足；架構論點無法區分 Strata／官方或 Nano／Qwen4；時間點論證不成立；漏列任務設計、配置因素、Hermes context 壓縮 | 已採納，結論改為「尚未定論」並排序假說 |
| 10 | 次要 | none 對應 low 是 capy-flash 自己的行為，非 Mistral 官方；真正未驗證的是空 THINK 預填 | 已採納 |
| 11 | 次要 | 候選上限的界：只有 p_max < 0.098 才可能截 | 已採納 |
| 12 | 次要 | prefill 路徑未審；reviewer 核對與 decode 一致；GGUF 載入轉換兩輪皆未審 | 已採納 |
| 13 | 次要 | 停止條件只有 `</s>` | 已採納，P3-5 |
| 14 | 次要 | README 的 Nano 4-bit 數字不是現役檔；33 倍而非 20–30 倍；agentic 測試有干擾 | 已採納 |
| 15 | 次要 | indexer FP16 不等於與官方選擇集合一致 | 已採納，改 ⚠️ |
| 16 | 次要 | 隨機 seed 須在 `parse_rid` 範圍內，並在多槽測試 | 已採納，寫入 P0-3 |
| 17 | 細節 | README 提到不存在的 05_REVIEW.md | 本檔即是 |
| 18 | 細節 | 行號漂移：default_effort 為 :95；補引 E2E :186、wide_write4/4d | 已採納 |

Reviewer 確認成立的部分：F-S2 確定缺陷；F-S1 為條件式缺陷；DMTP 與 head cohort 不用於取樣請求；GDP（decode、prefill）、Wide residual、DSA、全部路由 kernel 與規格一致；引擎取樣順序與 vLLM 一致；penalty 拒絕、啟動訊息不符、`NC_FIXEXP`、Qwen4 Metal 取樣順序判讀正確。其餘行號引用經核對正確。

reviewer 的反例腳本（`kv_outlier.py`、`seed_alt.py`）留在其暫存目錄，未納入 repo；結論已摘入 02 §2.1、§4。
