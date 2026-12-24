# R3：多槽共用主幹權重運算（跨槽合批）

> 範圍：原始碼審查、理論模型、隔離原型。未載入模型、未使用 Mac GPU、未改 main 與現役 8080。
> 原始碼版本：f32a0c8（引擎與部署中的 96634f1 相同）。
> 標記：**[原始碼]** 讀程式碼確認；**[模型]** 由 `tools/nano_multislot_model.py` 推算；**[原型]** 由 `proto/` 測試在 Linux CPU 上跑過；**[待測]** 需要小豆在 Mac 上量。

## 0. 結論

1. **[原始碼]** 現在四槽各自跑完整前向，每個 token 各讀一次 5.33 GB 主幹與專家權重。權重只有一份（唯讀共享 mmap），但讀取沒有共享，所以 GPU 頻寬被四槽輪流吃掉，四路總量約等於一路（實測 4 路 108 tok/s 對 1 路 107.7 tok/s）。
2. **[原始碼]** 主幹 GEMV、LM head、MoE 專家計算、combine、rmsnorm 都已是「逐列」運算，而且 GEMV 已有 NT=8 的範本（`nc_multi_gemv6_gguf_8`、`nc_gemv_gguf_8`），每列累加順序與 NT 無關。真正綁定「同一槽連續 token」的只有 6 個 kernel：`nc_gdp_step`、`nc_(q4_)dsa_kv_write`、`dsa_select_buf`（indexer scores/topk）、`nc_(q4_)dsa_attn_part/merge`、`nc_route2_dedup`（T≤4）、`nc_moe_fused_dedup*`（`SmallExpGroup.q[4]`）。
3. **[模型]** 合批後四槽一般解碼總量約 231 tok/s（每槽 58），DMTP5 k1 四槽總量約 254 tok/s（每槽 64）；目前是總量約 108、每槽約 27。單一請求速度不變。這個收益成立的前提是每列有效算力 ≥4 TFLOPS；若只有 2 TFLOPS，8 列就變成算力瓶頸，DMTP 四槽只剩約 130 tok/s。**有效算力是最大未知數，第一個實測（X0）就是量它，而且不需要改任何程式。**
4. **[原始碼] 新發現 R3-F1**：B2 的 `ArenaLayout`（`nc_slot_row_abi.hpp`）把 K、V 每位置寫死為 512 B（fp16），但現役已是 Q4 KV 每位置 144 B（`nc_engine.mm:216`）。照 B2 配置連續 arena，256K 每槽 K+V 會配 2.00 GiB 而不是 0.56 GiB，四槽多配約 5.7 GiB。建議改用「每槽指標表」，沿用各槽既有 buffer，不重新配置。
5. **[原始碼] 新發現 R3-F2**：`nc_moe_dedup_small`/`nc_route2_dedup` 把同專家的工作項存進 `SmallExpGroup.q[4]`，第 5 個以後用 `if (c < 4u)` 直接略過（`nc_kernels.metal` 2840-2845）。T≤4 時一列不會重複選同專家，所以安全；但若只把 T 上限調到 8 而不加寬 `q[]`，共用同一專家的第 5～8 列會**靜默丟失專家輸出**。原型改成溢位就拒絕。
6. **[原型]** 規劃器與專家分組原型在 CPU 上通過：四槽 k=2（每槽 3 列，總 12 列 > 8）連續 1000 輪，任何一槽最多只被跳過 1 輪；在與引擎相同的「每列自有累加順序」下，200 次隨機批次共 900 列與單列結果逐位元相同。
7. 精度：這是**架構變更**，不改量化、不改 KV 格式、不新增權重副本。GEMV 路徑依原始碼推論可逐位元不變 **[待測]**；MoE 在 T=1 用 `nc_moe_fused*`、T≥2 用 `nc_moe_fused_dedup*`，是不同程式碼，可能有末位捨入差 **[待測]**，驗收時要量。

## 1. 現況（原始碼）

| 位置 | 內容 |
|---|---|
| `nc_engine.mm:3569-3585` `make_execution_slot` | 每槽一個子 Engine，權重指標指向擁有者，`s.q` 是新的 command queue，沒有 residency set（R0 M2） |
| `nc_engine.mm:4464-4534` `run_multi_rid` | 每槽一條執行緒跑 `run_serve_protocol`，啟動日誌印 `device_row_batch=0` |
| `nc_engine.mm:1196-1222` `alloc_scratch` | 每槽自己的 KV（每層 `kc`/`vc`/`ikc`）、`CONVALL`（32×16896×3×4 B）、`RECALL`（32×196608×4 B） |
| `nc_engine.mm:2163` | `multi_gemv_arr` 的 NT：M=1/2/3/4 各自範本，M=5..8 用 NT=8 |
| `nc_engine.mm:322,1354` | `gemm_min_m=16`、`mps_min_m=128`：≤8 列一定走 GEMV，不會切到 MPS GEMM |
| `nc_engine.mm:2376,2416` | MoE 去重只在 `T>=2 && T<=4` |

所以今天「多槽」是多條獨立管線在同一顆 GPU 上排隊，不是合批。

## 2. 逐 kernel 跨槽可行性

「逐列」= 每列只讀自己的輸入、寫自己的輸出，可以直接混入其他槽的列。

| Kernel / 步驟 | 現況 | 跨槽需求 | 改動量 |
|---|---|---|---|
| embed、`read2`/`write_read`（rmsnorm＋殘差） | 逐列 | 無 | 0 |
| `multi_gemv_arr`、`gemv_t`、`fwht`、LM head | 逐列，NT≤8 範本已存在 | 無 | 0 |
| `nc_gdp_step`（2442） | grid 24 TG（每 head 一個），TG 內依序跑 T 個 token | grid 改 (24, 槽數)，每組從指標表讀該槽 conv/rec/hist，TG 內只跑該槽自己的列 | 中 |
| `nc_(q4_)dsa_kv_write` | 寫 `pos0+t` 到單一 cache | 每列 `position` 與該槽 cache 位址 | 小 |
| indexer：`nc_layernorm`→`multi_gemv`→`dsa_select_buf`（scores 1364、topk 1414） | 一份 `ikc`、共用 `pos0` | 每列 `n_keys`、該槽 `ikc`；短列直接早退 | 中 |
| `nc_(q4_)dsa_attn_part`/merge | 共用 cache 與因果長度 | 每列 cache 位址與 `n_keys`，SEL 已是逐列 | 中 |
| `nc_route2_dedup`（2761） | `s_idx[40]`，T≤4；TG 有 8 個 simdgroup | `s_idx[80]`、`s_w[80]`，T≤8 剛好一 simdgroup 一列 | 小 |
| `nc_moe_fused_dedup*`（1923） | `q[4]`、累加陣列 `[4]` | 加寬到 8，或溢位時拆兩組（R3-F2） | 小～中 |
| `nc_moe_combine`（1999） | 逐列，rank 0..9 固定順序 | 無 | 0 |
| argmax／取樣 | 逐列 | 每列寫回自己槽的輸出位置 | 小 |
| MTP draft（`encode_mtp` 3016、`encode_draft_head` 3264） | 每槽自己的 MTP 狀態與 ring | 同上：MTP 權重共讀，狀態用指標表 | 中 |
| `nc_restore_state`（3166） | 單槽 | 逐槽各自執行，不需合批 | 0 |

需要真正改 kernel 的就是 GDP step、DSA 三段、MoE 去重兩支，共 6 處。

## 3. 狀態定位：指標表，不用新 arena

| 方案 | 做法 | 記憶體 | 風險 |
|---|---|---|---|
| A. B2 連續 arena | 四槽狀態放進同一塊大 buffer，用 slot stride 定位 | 要重新配置；照 B2 現行公式（512 B/位置）在 256K 每槽多配約 1.44 GiB | 需改配置流程；B2 公式已過時（R3-F1） |
| **B. 每槽指標表（建議）** | 每槽把既有 buffer 的 `gpuAddress` 填進 `SlotTableV1`（240 B），kernel 依列的 `slot` 取位址 | 不重新配置，只多 4×240 B 表＋約 20 MB 級（估）的 8 列解碼暫存 | 合批的 queue 必須讓四槽 buffer 都常駐：把四槽狀態 buffer 加進同一個 residency set，或每個 CB 對它們 `useResource`（與 R0 M2 一起修） |

原型 `proto/nc_xslot_batch.hpp`：
- `SlotTableV1`：8 層 DSA 的 k/v/ik 位址、conv、rec、rhist、chist、`maxctx`、`kv_row_bytes`（144 或 512）、`lease_generation`。`valid_tables` 拒絕任何跨槽重複的可寫位址、缺失狀態與不合法 row bytes。
- `XRowV1`（32 B）：`slot, token, position, n_keys, row_in_slot, slot_rows, slot_row0, flags`；flags 標記是否走 indexer（`position+1 > 2048`，與 `fast_dsa` 判斷相同）、是否為 verify 列、是否保留 rollback history。

## 4. 排程：一個解碼工作者，整窗打包

1. 各槽執行緒不再自己 commit 解碼，而是送出 `Intent`（plain 1 列，或 verify k+1 列）。
2. 單一 GPU 解碼工作者每輪收齊「所有正在解碼的槽」或等滿約 0.3 ms 就出批（等待上限 **[待測]**）。
3. `plan_batch`：從游標開始輪轉；一個槽的 verify 窗**整窗**放入或整窗延後，絕不拆開（GDP 遞迴與因果遮罩要在同槽內完成）；第一個被延後的槽成為下一輪起點。上限 8 列。
4. 拒絕：過期 lease、Prefill/Error 相、超出 context、同一輪同槽兩個 intent、token 越界。
5. Prefill 與 Vision 不進解碼批，沿用 R2 的 GpuShare 時間片（每片 ≤5 ms，最多 1 片在飛）；解碼批優先。這同時解決 R0 指出的「長 prefill 讓其他槽解碼停住」。
6. 完成後沿用 B2 `classify_completion`：同一 CB 有錯就全部列作廢重做，fence 未知就毒化不再重用。

**[原型]** 四槽同時 k=2（每槽 3 列，總 12 列）時，每輪服務 2 槽 6 列，1000 輪中任一槽最多連續被跳過 1 輪。四槽 k=1（8 列）一輪全收。

## 5. 不同上下文長度

每列自帶 `n_keys`。短列不需要 indexer（≤2048 直接看全部 key），長列每層要掃一次 indexer cache。**[模型]** 4 槽一般解碼、C=4 TFLOPS：

| 四列 context | 每步讀取 | 每步時間 | 總量 |
|---|---|---|---|
| 4K×4 | 7.50 GB | 17.35 ms | 231 tok/s |
| 256K＋4K×3 | 8.09 GB | 18.71 ms | 214 tok/s |
| 64K/32K/8K/2K | 7.71 GB | 17.82 ms | 224 tok/s |
| 256K×4 | 9.85 GB | 22.77 ms | 176 tok/s |

一條 256K 列只讓整批慢約 8%，比讓它獨占 GPU 好得多。D1（indexer 單 TG topk）修好後長列的成本還會再降。

## 6. 不同專家路由

**[模型]** 獨立均勻路由下，8 列 80 個專家呼叫平均有 74.7 個不同專家，去重只省 6.6%。專家只占單列讀取的 13%，所以跨槽收益幾乎全部來自**主幹與 LM head 只讀一次**，而不是專家重疊。真實路由有偏（router bias、同主題），重疊會更高，屬加分 **[待測：X3 量專家直方圖]**。

MoE 分組的正確性條件（原型已檢查）：
- 每列 10 個專家互不相同（重複就拒絕）。
- 每組工作項數 ≤ 列數；超過容量拒絕，不可靜默丟棄（R3-F2）。
- combine 依每列 rank 0..9 固定順序相加，和誰同批無關。

## 7. 與 DMTP5 整合

每輪兩段，每段都跨槽合批：
1. **Draft 段**：所有在 spec 模式的槽一起跑 MTP 層與 draft head（MTP 權重讀一次，各槽 MTP 狀態走指標表）。
2. **Verify 段**：每槽 k+1 列一起進主幹前向（k=1 時四槽共 8 列）。
3. 每槽各自判定接受長度，各自用自己的 rhist/chist `restore_state` 回滾。回滾不需合批。

相位不同的槽可以混在同一批：plain 槽 1 列、verify 槽 2 列、溫度取樣槽（R4 完成後）也一樣是列。今天 `use_spec` 只在 greedy 時開（`nc_engine.mm:4234`），溫度取樣槽只能以 plain 列加入，R4 處理。

**[模型]** DMTP5 k1，α=0.577：

| 槽數 | 列數 | C=2 總量/每槽 | C=4 總量/每槽 | C=8 總量/每槽 |
|---|---|---|---|---|
| 1 | 2 | 107/107 | 107/107 | 107/107 |
| 2 | 4 | 128/64 | 174/87 | 174/87 |
| 3 | 6 | 129/43 | 221/74 | 221/74 |
| 4 | 8 | 130/32 | 254/64 | 256/64 |

一般解碼（每槽 1 列）：4 槽 C≥4 時 231 tok/s（每槽 58）。

## 8. 算力是最大未知數

每列約 11.9 GFLOP。T=1 時實際只用到 0.97 TFLOPS，因為被頻寬卡住。合批後列數增加，算力需求線性上升，頻寬需求只微幅上升。**[模型]** 交叉點：C=2 TFLOPS 時 3 列就轉為算力瓶頸；C=4 時 8 列；C≥8 時到 32 列都是頻寬瓶頸。

現行 GEMV kernel 每次邊解 Q8_0 邊做 FP32 FMA，8 列時能達到多少有效算力沒有任何證據。**這決定 U-PR-1 值不值得做**，所以第一個實測就是 X0。

## 9. 精度與正確性

- 不改權重、量化、KV 格式；不新增權重副本；狀態仍每槽獨立。屬架構變更。
- **[原始碼]** GEMV：`nc_multi_gemv6_gguf<NT>` 每個 lane 對每列按相同 K 順序累加，再 `simd_sum`；NT 只決定一次算幾列。推論同一列在 NT=1 與 NT=8 下逐位元相同 **[待測：編譯器可能對不同範本做不同 FMA 合併]**。
- **[原始碼]** MoE：T=1 走 `nc_moe_fused*`（`nc_dot1/nc_dot2`），T≥2 走 `nc_moe_fused_dedup*`（`nc_dot4_multi_t`），是不同函式，可能有末位差。目前 verify T=2 已在生產使用這條路，所以這不是新精度類別，但合批後原本 T=1 的 plain 槽會改走 dedup 路徑，要量。
- **[原型]** 在「每列自有累加順序」條件下，900 列批次結果與單列逐位元相同（toy 模型，證明設計條件，不代表 Metal 實機）。

驗收門檻（建議）：
1. 同一 prompt、greedy、單槽 vs 四槽合批：前 512 token 完全一致；若不一致，第一個分歧點的 logits 最大絕對差 ≤1e-3 且 top-1/top-2 差 <1e-3（即捨入級分歧）。
2. 四槽各自 KV/狀態雜湊在合批前後與各自單跑一致。
3. 錯誤注入：一列錯誤時整批作廢，其他槽不得提交（B2 `classify_completion`）。

## 10. 記憶體

| 項目 | 增量 |
|---|---|
| 權重 | 0（仍是單份唯讀共享） |
| 各槽 KV、indexer、GDP 狀態、hist | 0（沿用既有 buffer） |
| 指標表 | 4×240 B |
| 8 列解碼暫存（HQ/AQ/AHQ/LOGITS 等） | 約 20 MB 級（估，`alloc_scratch` 公式 T=8） |
| 若照 B2 arena 重配（不建議） | 256K 四槽約 +5.7 GiB（R3-F1） |

## 11. 最小實作順序（U-PR-1 拆分，每步可單獨驗收）

| 步驟 | 內容 | 驗收 |
|---|---|---|
| X0 | **不改程式**：`bench_dispatch` 以同槽 T=1/2/3/4 量單次前向時間 | 得到 t(T)，推出有效算力 C |
| X1 | 合批 queue 的 residency set 收入四槽狀態（與 M2 一起） | 四槽並行時解碼時間不退步 |
| X2 | 指標表＋`XRowV1` 上傳；plain-only：GDP step、DSA 三段改讀指標表；MoE 維持 T≤4 | 2～4 槽 plain 合批，門檻 9.1/9.2 |
| X3 | `route2_dedup` 與 `moe_fused_dedup` 擴到 T≤8、加寬 `q[8]`；量專家直方圖 | 8 列正確；統計實際不同專家數 |
| X4 | 單一解碼工作者＋`plan_batch` 輪轉；prefill/vision 走 R2 時間片 | 公平性：任一槽連續跳過 ≤1 輪；P99 token 間隔 |
| X5 | DMTP5 兩段合批（draft 段、verify 段） | 四槽 DMTP 總量、各槽 α 不變 |

X0 若顯示 T=4 前向時間 > 1.6×T=1，代表 GEMV 已接近算力瓶頸，X2 以後要先改 GEMV（例如 simdgroup matrix／Metal 4 tensor 路徑，屬 U-PR-2 類精度關卡）再談合批。

## 12. 給小豆的實測設計

| 編號 | 方法 | 不影響 8080 的條件 | 產出 |
|---|---|---|---|
| X0 | 隔離實例跑 `bench_dispatch`，`NC_T`（或 verify 窗）=1,2,3,4，各 200 次取中位數 | 8080 閒置時段；結束即卸載 | t(1..4)、GPU 時間（`GPUEndTime−GPUStartTime`） |
| X0b | 同上，以 Instruments Metal System Trace 看 GEMV kernel 的 ALU 與記憶體使用率 | 同上 | 判斷 GEMV 在 4 列時是頻寬還是算力瓶頸 |
| X3 | 在現有解碼路徑加只讀統計（每層專家 id 直方圖），跑 4 段不同主題對話 | 研究分支建置 | 實際重疊率，取代均勻假設 |
| X2-acc | 單槽 vs 合批 greedy 逐 token 比對 | 研究分支建置 | 門檻 9.1 |

## 13. 原型與重現

```
cd docs/research/nano-metal-perf-r0
python3 tools/nano_multislot_model.py --check       # 模型，輸出存於 multislot_model_output.txt
g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/t proto/test_nc_xslot_batch.cpp && /tmp/t
```
原型也在 `-fsanitize=address,undefined` 下通過。輸出存於 `proto_test_output.txt`。原型不進引擎建置。

## 14. 風險與不做的事

- 不做「四槽合成一份 KV」或任何權重複製。
- 不把 prefill 混進解碼批（prefill 走 MPS GEMM，捨入不同，且會拉長解碼延遲）。
- 合批後單一請求延遲會略增（8 列一步 24.8 ms 對單槽 14.6 ms，但每步產出 4 槽的 token）。只有一個槽在跑時，工作者直接走現行 T=1/T=2 路徑，不等待。
- 正式合併需另行批准（U-PR-1）。
