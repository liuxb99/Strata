# R4 X1 真機離線條件接受機率，2026-12-24

Mac native 0.1.93，單份原 IQ3 + 同既有 DMTP5 pack，Q4 KV 4096 context，`--draft-k 1 --gen 64 --x1-capture`，既有 greedy target verify row0 capture，真模型、非合成 logits。三組明確合成 token ids（不是代表性自然語言語料），143 rows encountered / 64 bounded captured / 79 omitted。錄到的前兩條 prompt 51/13 rows，第三條沒有 sample。原始 capture 67,110,428 bytes 保存在本機，SHA256與同條件重現資料見 evidence manifest。

| T | 同一 greedy prefix 上、原 Metal sampler 條件概率估計 |
|---|---:|
| 0 | 0.265625 |
| 0.3 | 0.261151920 |
| 0.7 | 0.228346844 |
| 1.0 | 0.201962307 |

使用原現行 top_k=0 / top_p=1 / min_p=.005、詞表 262144，GPU 原有 fence 後擷取，分析器驗收 row argmax & draft ID、有限logits、position連續性、完整檔案及 trailer。沒有變更正式 sampler，也未開啟 sampled DMTP；不代表真實 TDSM 非零溫度接受率、速度或輸出分布驗收。選擇固定合成路徑並設 cap 所產生的偏差清楚保留；正式代表性語料、多 seed、多槽與TDSM拒絕rollback安全驗證仍 NOT_VERIFIED。原R1服務已恢復，Swapout零增量；raw真實模型logits不推Git。
