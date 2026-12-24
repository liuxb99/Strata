# K1 選定真權重 GPU 微基準（追加證據，數值 PASS／RL4 速度閘 FAIL）
原先 K0/F1 合成包、F1 真 GDP 包不變。此次 exact selected fixture SHA aaa4cc9f…，K0基底 ed524f6 shader14b91e0e… 與 K1 fragment 8ce6e9ca… 精確逐 byte append 成 b91bca27…；整合僅 standalone library，非 engine 或 serving。9 個真 Q8 權重，分四種矩陣族群獨立讀取（969,590,784 logical bytes 總量，非整份模型，最大單權重855,638,016 bytes）、固定 synthetic input，同一 library、K0 M1–8 exact width baseline與 RL2/4/8；3 warmup、20 measured per cell，4×4×8×20=2560真 GPU samples。完整 raw receipt、source、parser、contract、fragment、獨立 parser replay 均附。
 
實際 2026-12-25 00:40 Taiwan（UTC 12/24 16:40）：Exit0，stderr空，pressure1、idle/queue0、四槽Q4_0/image1/shareRO unchanged、Swapout0，最低 Free 見 verification.json。1152 first/last row hashes、256 sampled CPU oracle tuples、96 comparator、128 width parity，所有 sampled native bitexact、guards，完整 benchmark 無 full forward/routed experts。CPU contract576 shapes、24 plans pass；offline parser positive1 + negative10 independently replay logs byte-exact；actual parser summary byte-exact replay.

| 族群 M=8 | K0 p50 ms | RL2 p50 ms | RL2 相對 K0 | RL4 p50 ms | RL8 p50 ms |
|---|---:|---:|---:|---:|---:|
| GDP layer0 six projections | .199479 | .169687 | -14.93% | .181667 | .468313 |
| LM head | 2.255688 | 1.897375 | -15.88% | 1.875958 | 5.261687 |
| shared W1 standalone | .057375 | .047875 | -16.56% | .063917 | .105188 |
| dense W1 layer0 | .133833 | .112417 | -16.00% | .147146 | .306208 |

GDP M5/6 RL2 vs K0 -31.93%/-32.99%；M1 dense RL2 +0.93%，LM M5 RL2 +0.01%，不是全形狀一致改善。RL4 M8 相對 RL2 ratio GDP1.0706 / LM0.9887 / shared1.3351 / dense1.3089，全部不符最少25% reduction 閘，故 RL4 速度 FAIL；RL8 M8四族皆退化，不應整合差候選。RL2僅列後續候選，未驗混合完整 kernel、server、DMTP、跨槽、長 context、整模型速度或F1組合。GPU P50為本微基準，沒有 DRAM counter 或 occupancy 真實量測；不得從四群百分比推出 tok/s。
 
## 重播 
`python3 verify.py` 檢查 result/hash/OS安全/精確 append/原 parser replay/既定 RL4 gate。 `shasum -a 256 -c SHA256SUMS` 驗證此包，不需模型/GPU。
源碼原樣保留，guard另為 portable 版（只將四個私有掛載路徑替換為環境變數 K1_REVIEWED_SOURCE_ROOT/K1_REVIEWED_COMBINED_MSL/K1_REVIEWED_K0_MSL/K1_EXISTING_MODEL），**未執行 portable guard**；原 guard SHA附 original-guard.sha256。原生執行需 root scope/reviewer/expiry/所有同一 pins 與資源閘，fixture macro K1_EXECUTION_REVIEWED 必須明確開啟；不可以另外啟動正式模型。無原模型、個人絕對路徑、憑證或二進位檔。
