# 05 合批正確性：上下文、路由、接受率、取消、閒置（Q5）

原則：**狀態永遠留在原槽**。合批只讓「逐列」kernel 一次處理多槽的列；有狀態 kernel 在同一個 CB 內每槽一段，綁該槽自己的 buffer，
參數（T_seg、pos0）與今天單槽 T=k+1 的呼叫完全相同。

## 1. 每槽保留的狀態（不得共用、不得合併）

| 狀態 | buffer（每槽一份） | 寫入者 | 合批後 |
|---|---|---|---|
| DSA K/V（Q4，144 B/位置） | `kc[lid]`、`vc[lid]` | `nc_q4_dsa_kv_write` | 該槽段寫該槽 cache，pos0＝該槽位置 |
| indexer key（fp16，256 B/位置） | `ikc[lid]` | 同上 | 同上 |
| indexer 分數／選集 | `SCORES`、`SEL` | `nc_dsa_scores/topk` | 用該槽自己的 SCORES/SEL（不共用批次暫存，段間才可並行） |
| 注意力部分和 | `PACC`、`PML` | `attn_part/merge` | 用該槽自己的 |
| GDP conv／遞迴 | `CONVALL`、`RECALL` | `nc_gdp_step` | 該槽段 |
| GDP 回滾歷史 | `RHIST`（8 列）、`CHIST` | `nc_gdp_step`（hist_on） | 該槽段；`MBUF` 決定下一回合 `nc_restore_state` |
| MTP ring（INT8） | `MTP_KC/VC/KS/VS` | `nc_mtp_kv_ring_append_i8` | R8 仍在各槽草稿段；R9 合批時每槽一段 |
| proxy head 動態詞表 | `PROXY_*` | `encode_mtp_flush_ctx` | 各槽 |
| verify 結果 | `OUTTOK`、`HROWS`、`IDS` | epilog | 批次 epilog 寫回各槽 |
| 位置、Tc、Lm、cached、ss_ | CPU（每槽執行緒） | 接受邏輯（`nc_engine.mm:4631-4690`） | **不變**，仍由各槽執行緒在批次完成後執行 |

## 2. 情境

| 情境 | 風險 | 機制 | 驗證 |
|---|---|---|---|
| 上下文長度不同 | 一列看錯長度或錯 cache | 每段帶自己的 pos0；`pos0+T>2048` 的 indexer 判斷逐段做（與 `fast_dsa:2329` 相同）；短段不跑 scores | 四槽 4K/32K/128K/256K 混合，逐槽 token 與 KV/indexer hash 對單跑 |
| 專家路由不同 | 分組丟列、越界 | T≤8 分組採 HIP 分裂規則；`SMGRP` 擴到 80 項；grid 仍按 T×10 上限 | 原型 20 萬批全對（`evidence/proto_xsv_output.txt`）；Metal 單元測試同條件 |
| 草稿接受率不同 | 某槽回滾錯位 | 接受與 `MBUF` 由各槽執行緒照舊計算；`RHIST` 每槽 8 列足夠 k≤3 | 逐槽 accepted 序列、GDP hash 對單跑 |
| mixed depth（有的槽 2 列、有的 4 列） | 視窗被拆開 | 規劃器只整窗放入或整窗延後，上限 8 列（原型：4/4/2/3 列 1000 輪，任一槽最多連續跳過 1 輪） | R10 正式驗收；R8 先固定 k1 |
| plain（溫度取樣）槽與 spec 槽同批 | 取樣槽被當成 verify | plain 段 rows=1、無 hist；epilog 只寫 LOGITS 給 CPU 取樣 | R8 允許但 A/B 先只測 greedy |
| 取消 | 取消槽的寫入污染別槽 | 取消槽的段只寫自己 buffer；完成後 lease generation 不符 → 丟結果、照今天 `cohort_abort` 路徑 `eng.reset()` | 取消注入：批次飛行中取消 1 槽，另 3 槽 token 不變 |
| 槽位閒置 | 等不到人 | 規劃器只收 live lease；只剩 1 槽時直接走今天的單槽路徑（不等待） | 1→4→1 槽動態增減 |
| GPU 錯誤 | 部分狀態已前進 | 照 B2：Error → 全批成員中止並重置；Unknown → 不重用、退出（與 cohort 今天的 `exit(5)` 相同） | 錯誤注入 |
| Prefill／Vision 同時在跑 | 解碼回合被長 prefill 拉長 | prefill 仍在該槽自己的 queue（不進批）；Vision 在 CPU | Vision 併發測試看 P95 token 間隔（07） |
| 同一槽兩個 intent | 狀態重入 | 規劃器拒絕（原型 `plan_round`） | 單元測試 |

## 3. 數值

- 逐列 kernel 若一律用固定 NT8 範本，則「同一列、同一輸入」的結果與同批有誰無關（每列 acc 獨立、K 順序固定）＝**批次不變性**，必須逐位元成立（S8-2）。
- 與今天 T=2 路徑相比：GEMV 由 NT2 範本變 NT8、MoE 共享專家由 T2 範本變 T8，**可能有末位差**（X0 已見 T2/3/4 對 T1 的末位差，max 5.2e−6，argmax 差 0）。
  驗收：前 512 token 一致；若分歧，第一個分歧點 top-1/top-2 差 < 1e−3（捨入級平手）。
- 有狀態段的參數與今天相同，GDP/DSA 結果應與今天逐位元相同。

## 4. 新發現

- **R7-F1（越界寫入）**：`SMGRP = nb(64 * 24)`（`nc_engine.mm:2093`）只放得下 64 組，但 `nc_route2_dedup` 會寫到 `groups[U]`，U 最多 T×10。
  T≤4 時 U≤40 安全；T≥7 且路由分散時 U 可到 80（原型：隨機 T 1～8 的 20 萬批中 22,545 批需要 >64 項）。**任何把 T 上限改到 8 的修改必須同時把 SMGRP 改成 ≥80 項**。
- **R7-F2（溢位與靜默丟列）**：`nc_route2_dedup` 的 `s_idx[40]`、`s_w[40]`（`nc_kernels.metal:2769-2770`）在 T≥5 會寫出 threadgroup 陣列；
  `if (c < 4u)`（`2846`）與 `nc_moe_dedup_small` 的 `gc[found] < 4u`（`1782`）在第 5 列起丟掉同專家的輸出（R3-F2 的具體位置）。原型重現：隨機 T 1～8 中 37,645 批會丟列，全部在 T≥5。
- **R7-F3（範本上限）**：`nc_moe_fused_dedup`／`nc_moe_fused_dedup_c` 的共享專家段只有 T=2/3/4 範本，`a0[4]`（`1923-1940`、`5333-5350`）；T>4 會走 else 分支：`nc_row_dot2_t<..,4>` 只算第 0～3 列，之後 `for (t < p.T)` 讀 `a0[4..7]` 越界，第 4～7 列的共享專家輸出錯誤。
  今天 `fast_moe` 以 `T<=4` 擋住（`nc_engine.mm:2418`），所以不會觸發；擴充時三處要一起改。
