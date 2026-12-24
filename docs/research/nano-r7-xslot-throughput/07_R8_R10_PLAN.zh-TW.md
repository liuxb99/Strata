# 07 R8～R10 工作計畫與小豆實機驗收矩陣

分工：Claude 做原始碼與 CPU 原型、審查；小豆做 Mac 建置、隔離實例實測與驗收。每一步都在研究分支、隔離 loopback 實例、預設關閉的旗標下做；
不碰 main、現役 8080、Monitor、Reclaim、Director。測試期間沿用既有 admission（85 GiB cap、單一 model owner）。

## 共同規則

- 每個實測臂：同一 binary、同一 metallib、同一四段 synthetic prompt、temperature 0、seed 43；perf 臂關閉 hash trace；correctness 臂另跑。
- 至少 3 組 perf 配對（不只 1 組），回報中位數與範圍；token 數 4×256 與 4×1024 各一。
- stdout/stderr 分開寫（X0 的教訓）。
- 只回報實測；模型值一律標「模型」。

## R8：跨槽 verify 合批（第一名）

| 步驟 | 內容 | 驗收（實測） | 停止 |
|---|---|---|---|
| R8-0 | **不改程式**：用 X0 harness（`nano-r3-x0-forward-isolated`）把 T 延伸到 5..8，量今天 kernel 的 T=8 前向 P50 與逐 kernel profile | 得到 t(8)、各段斜率；確認 MoE T>4 走的非 fused 路徑成本 | — |
| R8-1 | kernel 補丁 K1～K6、H1～H5（不含協調者）；Metal 單元測試：(a) `nc_gemv_q8_0_8` 對 NT1..4 逐列比對；(b) 8 列分組 vs CPU 參考（`proto/nc_xsv_group.hpp`）全對；(c) 同一列在 cnt=1..4 的路由專家輸出逐位元比對；(d) SMGRP 80 項無越界（隨機 T=8 路由 1 萬批） | (a)(b)(d) 必須全過；(c) 記錄差異 | **S8-0**：補丁後同槽 T=8 P50 > 30 ms → 停在 R8-1，回報 |
| R8-2 | `make_batch_context`、`encode_forward_xslot`、`seg_*_state`；先做離線 harness：4 個槽各自 prefill 不同 prompt 後，用 XSV 跑 64 回合 verify，與逐槽 T=2 verify 逐回合比對 | 各槽 OUTTOK、HROWS、RHIST、CHIST、KV/indexer hash 與逐槽版本：GDP/DSA 部分逐位元相同；logits 差異只在捨入級；argmax 全同 | 批次不變性（S8-2）任何位元差 → 先修 |
| R8-3 | 協調者 `nc_xslot_verify.hpp`＋服務 hook（H9～H12），`--serve-xslot-verify` | 單槽：與 off 完全相同；雙槽、四槽：HTTP 文字一致（或首個分歧點 top1−top2 < 1e−3） | — |
| R8-4 | 四槽 A/B：off（cohort on，現況 129 tok/s 臂）vs XSV | 端到端與 decode-only 總量；每槽 P95 token 間隔；GPU busy 聯集 | **S8-1**：decode-only < 165 tok/s → 停；**S8-3**：P95 間隔 > 1.5× → 調 W 或停 |
| R8-5 | 取消／錯誤／閒置注入：飛行中取消 1 槽、1→4→1 槽、人為 Error fence | 其他槽 token 不變、無毒化、無洩漏 lease | 任一失敗 → 停 |

R8 完成時的回報欄位：S8-0 的 t(1..8)、R8-4 的總量（3 組）、P95、正確性比對結果、記憶體增量（`currentAllocatedSize` 前後）。

## R9：草稿合批＋編碼重疊（第二名）

| 步驟 | 內容 | 驗收 | 停止 |
|---|---|---|---|
| R9-1 | 拆 `encode_mtp`／`encode_draft_head` 為逐列＋每槽段；離線比對 64 回合草稿 | 草稿 ID、MTP ring、PROXY_CTX 與逐槽版本逐位元相同 | 任何差異 → 停 |
| R9-2 | 協調者 queue 每回合 A（草稿）＋B（verify）兩 CB，CPU 在 A 執行時編碼 B；GPU 複製 IDS | 每回合 CPU 等待次數 = 1；露出的 CPU 間隙（B.GPUStart − A.GPUEnd）中位數 | — |
| R9-3 | 四槽 A/B：R8 vs R9 | 總量、α 不變 | 每回合 GPU 時間省 < 0.8 ms → 停在 R8 |

## R10：長上下文、mixed depth、穩定性

| 步驟 | 內容 | 驗收 | 停止 |
|---|---|---|---|
| R10-1 | `nc_dsa_scores` 多 query 打分（每 TG 讀一次 ikc、算該槽所有 query 列）＋R0 D1（topk 並行） | 256K 每層每列選集與順序逐位元相同；4×256K 總量 | 選集任何差異 |
| R10-2 | 合批下 mixed depth（k 每槽 1..3，D-Cut adaptive） | 規劃器整窗；接受序列、hist 回滾對單跑；k2 vs k1 總量 | k2 不勝 k1 → 固定 k1 |
| R10-3 | Prefill／Vision 與解碼批的時間片（R2 GpuShare，每片 ≤5 ms） | Vision 7 圖答案與首 logits 不變；text P95 間隔 | — |
| R10-4 | near-256K 四槽 60 分鐘穩定、記憶體壓力（swap 不增、min free） | 無毒化、無退化 | — |

## 小豆實機驗收矩陣（R8 起每輪都跑）

| 編號 | 槽數 | context | 負載 | 量測 | 門檻 |
|---|---|---|---|---|---|
| M1 | 1 | 4K | 1×256 greedy | 總量、文字 | 與 off 完全相同、速度不退 > 2% |
| M2 | 2 | 4K | 2×256 | 總量、文字、P95 | 文字一致；總量 ≥ +25% |
| M3 | 4 | 4K | 4×256、4×1024 | 總量（3 組）、文字、P95、GPU busy | ≥ 165（停止線）；目標 200～250 |
| M4 | 4 | 4K/32K/128K/256K 混合 | 4×256 | 各槽 hash、總量 | hash 與單跑一致 |
| M5 | 4 | 4×~250K | 4×128 | 總量、indexer 時間 | 記錄（R10 前不設門檻） |
| M6 | 4 text＋1 CPU Vision | 4K | R6 overlap 情境、7 圖 fixture | 圖答案、首 logits、text P95 | 圖與 logits 不變；P95 ≤ 1.5× |
| M7 | 4 | 4K | 取消、1→4→1、錯誤注入 | 其他槽 token、lease | 全部正確 |
| M8 | 4 | 4K | 溫度取樣槽混入（plain 列） | 取樣請求仍可服務 | 無錯誤（分布驗收另議） |

## 給小豆的第一步（不需改程式）

R8-0：在 X0 harness 上把 T 延伸到 5..8，量同槽 T=8 前向 P50 與 profile。這一個數字決定 R8 值不值得做：
- t(8) ≤ 21 ms：200～250 tok/s 有望（模型）。
- 21 < t(8) ≤ 30 ms：可做，但目標應降為 165～200。
- t(8) > 30 ms：先在 R8-1 修 kernel（NT8 Q8、MoE T≤8 fused），補丁後再量；仍 > 30 ms 就停。
注意：今天 T>4 的 MoE 走非 fused 的 `nc_expert_gemv_iq` 路徑（`nc_engine.mm:2494-2545`），R8-0 量到的是補丁前的悲觀值；
今天 T≥5 不走 `nc_route2_dedup`（`T>=2&&T<=4` 才走），所以 R7-F1/F2 不會被觸發；但 T 5..8 的非 fused 路徑從未驗收，R8-0 **只量時間、不拿輸出當正確性證據**，也不得在服務中開 T>4。
