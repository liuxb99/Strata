# 04 最小可裁決追蹤、原生 kernel A/B 與逐階段停止條件（Q4、Q6）

原則：先量能裁決最大項的東西，再寫 kernel；每一步分清 [實測] 與 [推估]。全部在隔離實例、研究分支、預設關閉的旗標下做，
不碰 main、正式 8080、Monitor、Reclaim、Director；沿用 R8-0 的獨占維護流程與 Swapout／strict free 收據。

## 階段 0：不改 kernel 的裁決量測（約 1 個維護窗）

| 編號 | 方法 | 已有工具 | 裁決什麼 | 成本 |
|---|---|---|---|---|
| **E1** | `--bench <tensor> --bench-m M`（`nc_engine.mm` `bench_matrix`），M=1,2,4,5,8；張量：一個 GDP in-proj 分片、`output.weight`、一個共享專家 w1 | 現成；只量舊 kernel | 8 列 GEMV 的實際 ms 與 TFLOPS（純 GEMV，不受其他 kernel 影響）；`gemm32` 一欄只當速度參考（half activation，不能採用） | 0 行程式 |
| **E2** | NT8 候選臂跑既有 stage-profile（`NC_PROF=1`，T=1,4,8，各 1 次） | R8-0 的 `x0-forward-r8` | **拆開 T8 的 3.2 ms 未知部分**：GEMV 家族、MoE dedup（路由＋共享）、route2_dedup、小 kernel 各多少 | 0 行程式（候選需推上研究分支供審） |
| **E3** | 每層實際 U 與 spill：`route2_dedup` 後把 `SMMETA[0]` 與 count==4 組數 blit 到 28×8 B 的除錯 buffer，CB 結束後印出；用**真實文字**的 8 個連續 token（不是 X0 的固定 ID） | 需約 30 行 host 碼，不改 kernel | 真實專家重疊（U）與重複讀取是否值得做 | 小 |
| **E4** | Xcode GPU 擷取／Instruments：NT8 各 kernel 的暫存器數、佔用率、記憶體讀取量計數器 | 手動 | H5（暫存器拖慢路由 kernel）是否成立；DRAM 實際讀取量 | 手動 |
| **E5** | 逐層第一分歧二分：`--trace`（`trace_flush`，每層 dump 殘差流）跑舊 T1 與候選 T1，找第一個不同 block，再用 `NC_SKIPM`／單 kernel 比對定位 | 現成 | A1～A6 哪一個實際觸發 | 0 行程式 |
| **E6** | X0 的 `X0_PARITY` 擴充成逐列（每列 bit_diffs、max_abs、argmax） | 約 10 行 | 數值驗收以列為單位 | 小 |

階段 0 的決策表：

| E2 顯示 | 先做 |
|---|---|
| GEMV 家族（multi_gemv6＋gemv＋共享）在 T8 > 13 ms | K1（列阻塞 GEMV），K0 一起 |
| MoE dedup（路由＋共享）在 T8 > 11.5 ms，且 E4 顯示佔用率低 | K2（共享專家移出） |
| route2_dedup 在 T8 > 1 ms | 併入 K2 做並行去重 |
| 以上都不成立 | 停，回報（不盲目加小優化） |

## 階段 1：K0 寬度正確化＋T1-canonical 數值（最小改動、同時是效能）

- 修改：Q8／fast codec 範本 NT 1..8 全實例化，host 依 M 選；`nc_gemv_q8_0` 補 5..8；路由分組 kernel 每成員沿用 T1 算式（03 N2）；注意力 `nsplit=32`；稠密 FFN w1 走 `_<M>`。
- A/B：舊 vs K0，T1..8，每格 200 次 GPU P50。
- 停止條件：T1 與官方舊 T1 logits SHA 不同 → 停（E5 定位）；T1..4 比舊路徑慢 >0.2 ms → 停；逐列對逐 token T1 任何位元差 → 停。
- 預期 [模型]：T1..4 回到舊值；T8 約 28.8 ms。

## 階段 2：K1 列阻塞 Q8 GEMV（最大收益）

- 修改：`nc_gemv_q8_0_rb<NT,RL>`（草稿 `proto/nc_gemv_q8_rb.metal.txt`），RL=2（控制組，應與今天位元相同）與 RL=4；`nc_multi_gemv6` 拆出 Q8 專用、無 switch 的分支，同樣 RL 阻塞。
- A/B：E1 同一組張量 RL2 vs RL4（再加 RL8），M=1..8；再跑 X0 T1..8。
- 數值：RL2/RL4 每列對 K0 位元相同（算式不變）。
- 停止條件：RL4 在 M=8 的單張量時間沒有比 RL2 快 ≥25% → 停 K1，回報；RL4 在 M=1 比 RL2 慢 >3% → 只在 M≥5 用 RL4。
- 預期 [模型]：GEMV 類回到 ≥520 GB/s；T8 約 23.4～26.1 ms；T1 因 R81-F1 可能 −1～1.5 ms（今天的單槽也受益）。

## 階段 3：K2 精簡路由 kernel

- 修改：共享專家移出 `nc_moe_fused_dedup_c`，用 K1 kernel 獨立兩次 dispatch；路由 kernel 只留 CNT≤4；route2_dedup 去重改成 32 執行緒並行（輸出順序與 HIP 分裂規則相同，R7 原型 `nc_xsv_group.hpp`）。
- A/B：E2 的 MoE 段時間、E4 佔用率、X0 T8。
- 停止條件：路由段每列時間沒有降到 ≤1.25 ms → 回報（已接近頻寬下限就不再加碼）；任何分組與 CPU 參考不同 → 停。
- 預期 [模型]：T8 約 20.9～25.2 ms。

## 階段 4（之後才考慮）

E3 顯示 U ≤ 60 時才做 `q[8]` 群組與間接 dispatch；小 kernel 融合；RB8；fp32 simdgroup matrix（需使用者接受數值改變）。

## 每階段共同驗收欄位

T1..8 GPU P50/P95（200 次）、逐 kernel profile（1 次）、T1 SHA vs 官方、逐列 max abs（目標 0）、跨寬度同列 SHA、
Swapout 不增、strict free ≥40 GiB、正式 8080 恢復收據。實測與推估分欄。

## 總停止線（取代 R7 的 30 ms）

- **K0＋K1＋K2 完成後 T8 ≤ 23 ms**：進 R8-2 跨槽（模型 225 tok/s，加 R9 255）。
- **23～27 ms**：仍進 R8-2（模型 196～225），但目標改為 ≥190 tok/s。
- **>27 ms**：改走 05 的 A 案（兩槽成對）。
