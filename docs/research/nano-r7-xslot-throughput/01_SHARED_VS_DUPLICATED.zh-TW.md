# 01 四槽到底共享了什麼（Q1）

原始碼 `d183c6d`。標記：**[原始碼]** 讀程式碼確認；**[實測]** 引自已歸檔證據；**[推論]** 由兩者推出。

## 1. 現行四槽結構 [原始碼]

- `run_multi_rid`（`nc_engine.mm:4745-4771`）：owner 加 3 個 `make_execution_slot` 子 Engine（`3621-3692`）。子槽的 `sec1/sec2/sec3/sec4_chunks`、
  MTP pack 直接指向 owner 的唯讀 buffer（**權重一份**），但每槽有自己的 `q`（command queue）、全部列暫存、KV、indexer cache、GDP 狀態與歷史、
  MTP ring、proxy head 可寫副本（約 16 MiB）。啟動日誌明寫 `device_row_batch=0`（`4771`）。
- 每槽一條執行緒跑 `run_serve_protocol`；DMTP 每回合 `run_spec_round`（`3378-3399`）：**一個 CB** 內依序 `encode_mtp_flush_ctx` → `encode_restore_state`
  → `encode_mtp` → `encode_draft_head` → `encode_verify_prefix`（T=k+1 的完整前向，不含 head）→ commit → `waitUntilCompleted`。
- cohort（`--serve-q8-head-cohort`，`4782-4844`）：兩槽以上 eligible 時，verify prefix 完成後各槽把 `CohortRow` 交給 `Q8Cohort`
  （`nc_q8_service_cohort.hpp:48-111`，等 200 µs 或湊滿 4 個請求），worker 用專屬 `head_q`：gather blit CB → wait → head CB（`nc_gemv_q8_0_<m>`，
  m≤4）→ wait → scatter blit CB → wait（`4825-4838`）；之後該槽再送 `submit_cohort_verify_epilog`（argmax，`3369-3376`）→ wait。
  單一請求時不 blit，直接一個 head CB（`4812-4823`）。

## 2. 逐層、逐 kernel 清單（每回合、每槽 T=2 verify）

| 階段（每 forward 次數） | kernel | 權重／資料 | 四槽今天 | 跨槽可否合批 | 備註 |
|---|---|---|---|---|---|
| embed（1） | `nc_embed` | embed 表 | 各自 | 可（逐列） | 讀量極小 |
| 首層 rmsnorm（1） | `nc_read_rms2` | norm 權重 | 各自 | 可（逐列） | |
| GDP 投影（32） | `multi_gemv_arr` j6 → `nc_multi_gemv6_gguf_<NT>` | Q8 主幹 | **4 次讀取** | 可（逐列，NT≤8 範本已存在） | `fast_gdp` `2279-2292` |
| GDP 遞迴（32） | `nc_gdp_step` | 該槽 CONVALL/RECALL/RHIST/CHIST | 各自 | **只能每槽一段**（狀態綁槽、列在槽內依序） | grid 24 TG（`2294-2309`） |
| GDP 輸出投影（32） | `gemv_t(wo)` | Q8 主幹 | **4 次** | 可 | |
| DSA QKV＋indexer key（8） | `multi_gemv_arr` j4 | Q8 主幹 | **4 次** | 可 | `fast_dsa` `2313-2317` |
| KV 寫入（8） | `nc_q4_dsa_kv_write` | 該槽 kc/vc/ikc、pos0 | 各自 | 每槽一段 | `2318-2328` |
| indexer（8，pos≥2048） | `nc_layernorm`＋`multi_gemv` j2＋`nc_dsa_scores`＋`nc_dsa_topk` | 該槽 ikc、SCORES | 各自 | GEMV 可合；scores/topk 每槽一段 | `2329-2341`、`2253-2277` |
| 注意力（8） | `nc_q4_dsa_attn_part`/`merge` | 該槽 KV、SEL | 各自 | 每槽一段 | `2342-2361` |
| DSA 輸出投影（8） | `gemv_t(wo)` | Q8 | **4 次** | 可 | |
| 稠密 FFN（12） | `nc_gemv_q8_0_<NT≤4>` / `nc_gemv_act_gguf_8` ＋ `gemv` | Q8 | **4 次** | 可 | `2590-2614` |
| MoE gate/down（28） | `multi_gemv_arr` j2 | Q8 | **4 次** | 可 | `2376-2379` |
| 路由＋去重（28） | `nc_route2_dedup`（T 2..4） | router bias | 各自 | 可，需 T≤8 擴充（R7-F2） | `2381-2397` |
| 路由專家＋共享專家（28×2） | `nc_moe_fused_dedup_iq3xxs/iq3s` | IQ3 專家、Q8 共享專家 | **共享專家 4 次；路由專家各讀各的** | 可；共享專家只讀一次、相同專家跨槽去重 | `2418-2492`；共享專家 T≤4 範本 |
| combine（28） | `nc_up_combine` | Q8 up | **4 次** | 可 | `2547-2561` |
| 殘差＋下一層 norm（72） | `nc_write_read` | norm | 各自 | 可 | |
| LM head（1） | `nc_gemv_q8_0_<m≤4>` | Q8 head 0.856 GB | **cohort：多半 2 槽共讀；無 cohort 4 次** | 已部分合批；NT8 才能 8 列一次讀 | `4782-4844` |
| verify epilog（每列 2） | `nc_argmax1/2`、`copy_rows` | 該槽 LOGITS/HROWS/OUTTOK | 各自 | 可（逐列），寫回各槽 | `2636-2651` |
| 草稿：flush/restore/MTP/proxy head | `nc_mtp_*`、`nc_restore_state`、`nc_gemv_1` | MTP pack（唯讀共享）、各槽 MTP ring 與 proxy | **4 份** | MTP 權重讀取可合；ring/restore 每槽一段 | `2977-2997`、`3028-3343`、`3345-3354` |

## 3. 實際共用程度 [實測]

TR `perf-on`（四槽 4×256 token，trace hash 關閉，只有 cohort 事件日誌）：334 個 cohort 事件中，
**277 個是 2 請求 4 列**（1 次 head dispatch）、56 個是 1 請求、1 個是 3 請求 6 列（2 次 dispatch），**沒有任何 4 請求事件**。
等待次數 277×3＋56×1＋1×6 = **893**，正是使用者回報的 893；小豆的單一事件 CB 候選把每事件降為 1 次等待 = 334。

[推論] 各槽回合長度不同（接受 0/1 個 token、CPU 發佈時間不同），200 µs 的會合窗只抓得到碰巧同時到的兩槽。
因此今天每回合四槽平均讀 head 約 2.19 次（613→335 的比例），而主幹、共享專家、路由專家、草稿仍是 4 次。

## 4. 結論

| 類別 | 每 4 槽回合讀取次數（今天） | 合批後可降到 |
|---|---|---|
| LM head 0.856 GB | 約 2.19 | 1（需 NT8） |
| 主幹 Q8 GEMV 約 2.97 GB | 4 | 1 |
| 共享專家約 0.75 GB | 4 | 1 |
| 路由專家 0.686 GB/列 | 每列一次（8 列） | 每「不同專家」一次（均勻路由約省 6.6%，實際重疊待 X3 實測） |
| MTP 草稿權重 | 4 | 1（R9） |
| 有狀態運算（GDP/DSA/MTP ring/restore） | 每槽一段 | 仍每槽一段（不需也不應合併狀態） |

主幹位元組（head＋主幹＋共享專家 ≈ 4.58 GB）占單列讀取的 87%，這才是四槽重複的大頭。
