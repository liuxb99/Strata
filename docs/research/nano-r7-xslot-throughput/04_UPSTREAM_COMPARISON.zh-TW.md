# 04 對照官方原生實作，沿用成熟方法（Q4）

本環境讀到的原始碼：本倉庫上游 CUDA/HIP（`engine/src/nemochonk/`，Strata 官方引擎）與 llama.cpp `3eb48dc7`（2026-12-24，
只稀疏取出 `ggml/src/ggml-metal/`、`tools/server/server-context.cpp`）。vLLM、SGLang、MLX 未在本環境逐行讀取，下表只列設計名稱，標「未核對」。

## 1. 本倉庫上游（CUDA/HIP）

| 技術 | 位置 | Nano Metal 現況 | 沿用方式 |
|---|---|---|---|
| verify 視窗 T=2..8 專家分組：每個不同專家只解碼一次，最多 4 對一組，**滿 4 自動開新組**，位元不變（相同 K 順序、fma 鏈、warp 歸約） | `ncx/ncx_hip_experts_dedup.cuh:1-20, 71-101`（`MAX_VP=80`、`k_group_verify_hip`） | `nc_route2_dedup`／`nc_moe_dedup_small` 只到 T=4，第 5 對以後 `if (c < 4u)` 直接丟（`nc_kernels.metal:1782, 2846`） | **直接移植分組規則**（原型 `proto/nc_xsv_group.hpp` 與 HIP 參考逐項一致，20 萬批 0 差異） |
| 單次 batched trunk verify＋一次 batched lm_head 讀取 | `nc_engine.cu:4860-4881` | 與 Metal 今天逐槽 verify 相同 | 已有；R8 把「一槽的 k+1 列」擴成「所有槽的列」 |
| prefill 專家分組（counting sort 成 16 對一組，tensor core） | `ncx/ncx_expert_grouped.inc:1-20` | Metal prefill 有 `nc_expert_gemm_mpp_*` | 解碼 8 列用不到；記錄為 T≥32 時的路線 |
| CUDA Graph 重播 | `nc_engine.cu:410,670-692`（R0 06） | 每回合重新編碼約 425 dispatch | Metal 對應為平行編碼（llama.cpp 作法）或 ICB；R9 先用平行編碼 |
| 跨請求合批 | 無（上游 serve 是單序列） | 無 | **兩邊都沒有**，R8 是新架構；所以更要沿用 llama.cpp 的 batch 語意 |

## 2. llama.cpp（Metal 與 server）

| 技術 | 位置 | 對 Nano 的意義 |
|---|---|---|
| 小批量 2～8 列 mat-vec：一個 TG 解一次權重區塊、重用給 `r1ptg`（2～5）列 activation | `ggml-metal-ops.cpp:2876-2948`（`mul_mv_ext`，Q8_0 在支援清單） | 與 Nano `nc_gemv_q8_0<NT>` 同類；Nano 已有 NT 範本，缺 NT8 的 Q8 快速版，補一行實例化即可（06） |
| MoE：≥32 token 才用 `mul_mm_id`（`map0` 依專家排序成 tile），否則 `mul_mv_id` 每個 (token, expert) 一次 | `ggml-metal-common.cpp:44-49`、`ggml-metal-ops.cpp:3030-3122, 3203` | 8 列解碼時 llama.cpp 不去重；Nano 的去重 kernel 已超前，只要修 T≤8 與容量 |
| server：每槽把 sampled token 與草稿 token 依序加入**同一個 batch**（各自 seq id 與位置），每次迭代 `batch.clear()` 後一次 decode | `server-context.cpp:724-778`（`handle_last_sampled_token`）、`4143` | 正是 R8 的語意：多槽多列聯合驗證、ragged 列數 |
| graph 編碼：主執行緒先編前 n_main 個節點並提交，同時 `n_cb`（1～2）條執行緒各自編碼剩下的 CB | `ggml-metal-context.m:488-518` | R9：verify CB 的編碼與 draft CB 的 GPU 執行重疊，不需 ICB |
| residency set 常駐 | `ggml-metal-context.m:491`（`rsets_keep_alive`） | R0 M2：合批 queue 要讓四槽狀態 buffer 常駐 |

## 3. 其他框架（設計名稱，未核對原始碼）

| 框架 | 作法 | 沿用點 |
|---|---|---|
| vLLM | continuous batching；所有請求的 token 攤平成一維、以 `query_start_loc` 表示每請求列範圍（ragged）；spec decode 每請求不同 draft 長度、拒絕取樣逐請求；fused MoE 依專家對齊 token | Nano 的 `Segment{row0, rows, pos0}` 就是 query_start_loc 的等價物 |
| SGLang | overlap scheduler：CPU 排程下一批與 GPU 執行重疊 | R9 編碼重疊 |
| MLX / mlx-lm | 小批量量化 matvec、`gather_qmm` 依專家排序 | 只作設計參考 |

## 4. 不另造推理引擎

R8～R10 全部是在現有 `Engine::encode_forward_fast` 的 kernel 上重排列與綁定：不換 kernel 家族、不換量化、不換 KV 格式；
新增的只有一個鎖步協調者（照 `nc_q8_service_cohort.hpp` 的 lease／generation／fence 分類寫法）、一個 8 列批次暫存，
以及三處 kernel 擴充（T≤8 分組、共享專家 T≤8 範本、Q8 NT8 實例）。
