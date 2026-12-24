# R8.1b E1 真機矩陣微基準（已完成；僅本項限定範圍）
依 Claude implementation plan `072b99e90c13fba8922573d54b2484c7fe5c248d`（E1），驗證 M1–8 的 GDP 六矩陣、LM head、shared W1、dense W1。並非正式模型四路 forward 或 R8-1 驗收。Mac Apple M5 Max 128GiB；2026-12-24 23:47 Taipei；8080 持續在原正式四槽 Q4 KV / CPU Vision Q8 / DMTP5 bundle，驗收窗口 10 次低負載直接 OS 採樣均 idle、正常 pressure=1、Swapout135268382 不變、最低 strict Free 23,173,709,824B（21.582GiB）。此為短窗口資源實測，不代表長期高負載共存。
 
## 來源和驗收範圍
- E1 原生主機源碼 SHA256 `1b96381d8712bb36e037fcb8dda19cc0f6ec06327a9cc37cf49e547f88b1c41b`；host binary `0f959515e97b200f00f0be59a0baade3699594eed022ef0bd95ec8a25152a278`（不提交 binary）；host syntax、link rc0。
- 參照 host R8-1 c55db3550667396df8696e7bf06d07d56de16cf5；正式 metallib SHA256 `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`（177 functions），runtime MSL SHA256 `d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372`（184 functions）。兩種 library 都使用已核 bytes；runtime OFF/ON 在同一程序，矩陣資料共享。
- 既有 main GGUF 基準 SHA256 為 `2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c`（先前獨立核對，非本輪全檔重新 hash），本輪確認大小40,598,237,632B、header 1048 tensors、九實際選取矩陣 Q8_0、兩程序實際 packed bytes SHA 9/9 一致；不下載、不修改權重。GDP K/V/beta 依正式 GGUF 排列 permute；紀錄的是實際 packed buffer bytes 雜湊。
- 3 arms: 官方庫 OFF、runtime 同 source OFF、runtime NT8 ON。4矩陣類 × M1..8 × 每 arm 20 個實際 GPU completed CB = 1,920 個有效測時，不帶 profiling；3 warmups 未計。各 cell 單次 dispatch，shared legacy M5–8 包含正式 GEMV + ReLU²；shared fused 部分僅 nrouted=0 的真 shared branch，未包含 routed 計算。FP32 activation 和累加，權重為原 Q8_0（原生 FP16 block scale）；沒有 half GEMM。
- Input 為固定合成 FP32，不是實際語言 hidden state；原始權重是真實模型矩陣。輸出 active rows 有限、非 active sentinel 保留、首末次 full output row SHA 一致。每 cell 抽樣 32 個實際輸出矩陣 row× M，獨立 FP64 Q8 dot + 正確飽和 ReLU²（如適用）對照。全部比較 **限定本次合成輸入**。
- 兩個原生程序 rc0、stderr 空；strict parser rc0，獨立重播 summary bytes 完全相等（SHA256 c505fa417bc89d448a9dc8d07e1250fe662d511ad42ea569dd2d6ce5331caca6）。640 official +1280 runtime samples，288+576 row fingerprints，64+128 sampled oracle receipts。每組相同 M 的官方/ runtime OFF 32/32 fingerprints exact；NT8 ON/OFF 32/32 exact；每個 case×arm（12組）所有共通 row 跨 M1–8 亦取樣 exact。這是矩陣 primitive 的證據，不是 R8-1 全模型取樣誤差已修。
- 單一選取矩陣配置，最大 LM head 權重855,638,016B，input98,304B，output8,388,672B；實測 native device.currentAllocatedSize before770,048B、after864,911,360B（約824.84MiB），這是 Metal device ledger 而非 physical backing/釋放量。

## 時間矩陣（毫秒：P50 / P95）

### gdp_layer0_split

| M | 官方 OFF P50/P95 | runtime OFF P50/P95 | NT8 ON P50/P95 | ON vs OFF P50 |
|---:|---:|---:|---:|---:|
| 1 | 0.0869 / 0.1690 | 0.0882 / 0.0954 | 0.0930 / 0.0976 | 5.48% |
| 2 | 0.0865 / 0.1581 | 0.0891 / 0.0956 | 0.1001 / 0.1056 | 12.39% |
| 3 | 0.0864 / 0.4185 | 0.0910 / 0.0943 | 0.1101 / 0.1127 | 21.00% |
| 4 | 0.0896 / 0.4631 | 0.0924 / 0.0994 | 0.1251 / 0.1275 | 35.45% |
| 5 | 0.1816 / 0.5830 | 0.1850 / 0.1912 | 0.1428 / 0.1711 | -22.83% |
| 6 | 0.2118 / 0.6021 | 0.2146 / 0.2334 | 0.1654 / 0.1848 | -22.95% |
| 7 | 0.2412 / 0.3237 | 0.2464 / 0.2670 | 0.1859 / 0.2035 | -24.56% |
| 8 | 0.1886 / 0.5906 | 0.1889 / 0.1923 | 0.2045 / 0.2079 | 8.26% |

### lm_head

| M | 官方 OFF P50/P95 | runtime OFF P50/P95 | NT8 ON P50/P95 | ON vs OFF P50 |
|---:|---:|---:|---:|---:|
| 1 | 1.4544 / 1.9385 | 1.4586 / 1.7862 | 1.4795 / 1.5587 | 1.43% |
| 2 | 1.4638 / 1.7127 | 1.4702 / 1.6436 | 1.4966 / 1.9165 | 1.80% |
| 3 | 1.5056 / 1.8514 | 1.4702 / 1.8599 | 1.4937 / 1.8105 | 1.60% |
| 4 | 1.4777 / 1.8120 | 1.4702 / 1.5775 | 1.5301 / 1.9449 | 4.08% |
| 5 | 2.2931 / 2.4632 | 2.2928 / 2.7345 | 1.6524 / 2.0952 | -27.93% |
| 6 | 2.6955 / 2.9783 | 2.6942 / 3.0818 | 1.8212 / 2.2427 | -32.40% |
| 7 | 3.0985 / 3.4040 | 3.0974 / 3.5332 | 2.0456 / 2.4800 | -33.96% |
| 8 | 2.1763 / 2.4945 | 2.1779 / 2.5900 | 2.2522 / 2.6617 | 3.41% |

### shared_w1_layer3_branch_only

| M | 官方 OFF P50/P95 | runtime OFF P50/P95 | NT8 ON P50/P95 | ON vs OFF P50 |
|---:|---:|---:|---:|---:|
| 1 | 0.0195 / 0.0664 | 0.0186 / 0.0191 | 0.0213 / 0.0220 | 14.08% |
| 2 | 0.0203 / 0.0863 | 0.0191 / 0.0203 | 0.0251 / 0.0267 | 31.37% |
| 3 | 0.0210 / 0.0907 | 0.0201 / 0.0217 | 0.0299 / 0.0320 | 48.60% |
| 4 | 0.0231 / 0.1070 | 0.0226 / 0.0246 | 0.0340 / 0.0367 | 50.74% |
| 5 | 0.0511 / 0.2267 | 0.0496 / 0.0523 | 0.0390 / 0.0422 | -21.38% |
| 6 | 0.0566 / 0.2594 | 0.0560 / 0.0578 | 0.0439 / 0.0470 | -21.59% |
| 7 | 0.0634 / 0.3016 | 0.0634 / 0.0663 | 0.0493 / 0.0540 | -22.30% |
| 8 | 0.0529 / 0.2397 | 0.0514 / 0.0584 | 0.0542 / 0.0627 | 5.35% |

### dense_w1_layer0

| M | 官方 OFF P50/P95 | runtime OFF P50/P95 | NT8 ON P50/P95 | ON vs OFF P50 |
|---:|---:|---:|---:|---:|
| 1 | 0.0448 / 0.1453 | 0.0448 / 0.0454 | 0.0550 / 0.0564 | 22.72% |
| 2 | 0.0463 / 0.1480 | 0.0468 / 0.0474 | 0.0620 / 0.0673 | 32.65% |
| 3 | 0.0503 / 0.1593 | 0.0504 / 0.0541 | 0.0717 / 0.0780 | 42.13% |
| 4 | 0.0529 / 0.0629 | 0.0542 / 0.0593 | 0.0829 / 0.0917 | 53.06% |
| 5 | 0.1248 / 0.1317 | 0.1263 / 0.1308 | 0.0958 / 0.1077 | -24.18% |
| 6 | 0.1443 / 0.2231 | 0.1466 / 0.1481 | 0.1130 / 0.1172 | -22.88% |
| 7 | 0.1646 / 0.2522 | 0.1670 / 0.1688 | 0.1259 / 0.1291 | -24.62% |
| 8 | 0.1260 / 0.1341 | 0.1344 / 0.1389 | 0.1408 / 0.1428 | 4.73% |

完整 `evidence/matrix.tsv` 含全部 96 個 matrix×M×arm cells，各自 P50/P95（GPU/host）、邏輯 packed bytes、由 P50 推導的 logical GB/s=bytes/GPU seconds、effective GEMV TFLOPS=2×rows×3072×M/(GPU seconds×10^12)、抽樣 FP64 誤差與 fingerprints 裁決。後兩指標是邏輯/運算量推導，不是 hardware DRAM bytes、L1/register occupancy、GPU 核心實際運算指令計數。較小矩陣重複使用可能在 cache；大於硬體 DRAM 標稱頻寬的推導值不得解讀為真正 DRAM throughput。ReLU²、routing、訪存、其他運算未計入 effective GEMV FLOPs 分子。

| 矩陣 | 九實際張量中 logical bytes | 所有 M/arm 抽樣 max abs | 最大相對 L2 |
|---|---:|---:|---:|
| GDP 六組 | 60,475,392 | 2.197921276e−7 | 1.174059039e−7 |
| LM head | 855,638,016 | 1.285225153e−7 | 8.474348987e−8 |
| shared W1 branch-only | 13,369,344 | 4.051656737e−7 | 1.331111596e−7 |
| dense W1 | 40,108,032 | 6.704189892e−7 | 1.691973337e−7 |

FP64 比較 scope=selected sampled rows，沒有自行設新容差或宣稱整體模型數值等價；完整 output row SHA 是另一個更強的取樣跨 arm/batch-width 等價檢查。

## E1 指向 K0 / R81-F1 / K1 的決策（下一輪待實作與真機）
1. **K0 寬度專用：優先。** 固定 NT8 對 M1–4 四種 primitive 全部較慢。以 runtime OFF 為 A：GDP +5.48% 到 +35.45%；LM head +1.43% 到 +4.08%；shared +14.08% 到 +50.74%；dense +22.72% 到 +53.06%。對 M5–7 則全部較快約21–34%，因舊泛用 NT8 對不完整列使用不同運算路徑，不能照搬到 M1。M8 全部仍微幅較慢（GDP+8.26%、head+3.41%、shared+5.35%、dense+4.73%）。按 exact M=1..8 寬度固定 NT 而非無條件 NT8 可避免小批運算浪費，並為後續逐 row 算式一致提供候選；K0 尚未執行。原 R8-1 full-forward T1 exact/serial row5/T8<=30 三門檻均未通過，E1 primitive 不能覆蓋該失敗。
2. **F1 Q8 專用 GDP multi 不含 codec switch：次優。** GDP 真實六個 Q8 矩陣全都符合 3072-K 的成熟 Q8 block。E1 在完整 M8 runtime OFF 0.18890ms 與 ON 0.20450ms；不代表 F1 省多少。必須同 K0 比較專用矩陣與真 T1 serving、四槽實測；不得把 microbench 的 cache/邏輯 bytes 推導當 full-forward 頻寬。Claude 正式 F1 門檻 T1 前向改善至少0.5ms，E1 尚無 F1 結果。
3. **K1 RL=4/8 row-blocking：有具體試驗基準。** LM head 是四案中最大矩陣，M8 runtime OFF 2.17790ms vs NT8 ON 2.25219ms（無改善）。K1 必須以未來 K0 exact RL2 作控制，RL4/8 保持實際 packed layout、同 activation 與取樣行、重用四列，並驗證 M8 RL4 較 RL2 改善>=25%；M1 若慢>3% 限定大 M。不能直接用舊 NT8 時間當 K0/RL2 實測，不能憑本輪宣稱暫存器壓力、L1 或 BW 真改善。路由專家 IQ3 branch 未執行；K2 split 的效果要另以 E2/E4 證據，不由 standalone shared W1 推斷。

## 可重現/保護
- `preflight.cpp` 為 CPU 原始 GGUF header read-only 檢查；`e1-kernel-bench.mm` 為獨立研究診斷，native source exact SHA 如上。原主線/正式 runtime 無更動。本次 CLI 已由 root 在安全條件下執行，外部 guard 每秒採樣、如果 pressure/swap/free/user work 不符合即安全停止；本 evidence 不附實機 private 路徑、服務配置或控制腳本。任何新執行都必須重新獨立審查、資源授權與守護，**不得**只憑 README 啟動或沿用歷史授權。
- `node parse-e1.mjs --official evidence/official/stdout.log --runtime evidence/runtime/stdout.log --official-rc evidence/official/parser-input.rc --runtime-rc evidence/runtime/parser-input.rc` 完全離線重播。
- `node derive-table.mjs evidence/summary.json` 重新產生 TSV。
- `node test-parser-e1.mjs` synthetic controls 11/11 expected（10 negatives＋1 positive）；synthetic fixture 不作真機證據。
- 本報告裁決：**E1 selected matrix timing/identity/取樣 numerical parity PASS**；整個 R8-1/K0/F1/K1、四槽、長 context/真 workload、DRAM counters **NOT_VERIFIED** 或既有 R8-1 FAIL。沒有發布新 kernel/正式引擎候選。
