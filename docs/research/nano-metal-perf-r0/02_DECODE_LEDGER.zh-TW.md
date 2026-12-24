# 02 Decode 五本帳（T=1 與 verify T≤4）

原始碼：`nc_engine.mm` 的 `encode_forward_fast`（2558-2650）、`fast_gdp`（2274-2306）、`fast_dsa`（2308-2358）、`fast_moe`（2360-2556）、`gemv`（1424-1505）、`multi_gemv_arr`（2161-2225）；kernel 在 `nc_kernels.metal`。數字由 `tools/nano_perf_ledger.py` 產生（B、D 節）。

## A. 模型結構（原始碼常數）

40 個 block：32 個 GDP 混合層＋8 個 DSA（NoPE MQA＋lightning indexer）混合層；32 個 FFN：28 個 MoE（512 專家、top-10、latent 768、hidden 4096、1 個 shared expert 4096）＋4 個 dense（12288）。寬殘差 3 條流 × 3072。詞表 262,144。（`nc_config.hpp:44-108`、`alloc_scratch` 1196-1222。）

## B. 權重型別（推論，R1 第一步核對）

- 主幹 4.996 B 參數；若除 router（28×512×3072，F32）外全為 Q8_0，大小為 **5.064 GiB**，與實測「trunk 5.07 GiB」差 0.006 GiB。程式也把 shared expert 的 `sh_code==NC_Q8_0` 寫成專用分支（`nc_kernels.metal:5281`、`4846`），與此一致。
- 專家 32.72 GiB → 3.116 bit/權重，即 IQ3_XXS（3.0625）為主、少量較高位元。

## C. 運算／頻寬帳本（每次 forward 讀取的位元組，GB）

| 群組 | T=1 | T=2 | T=3 | T=4 | 備註 |
|---|---:|---:|---:|---:|---|
| GDP in-proj 32×(18528×3072) Q8 | 1.935 | 同 | 同 | 同 | `fast_gdp` 一次 multi_gemv6 讀完 |
| GDP wo 32×(3072×1536) | 0.160 | 同 | 同 | 同 | |
| DSA 8 層 q/k/v/o/indexer | 0.244 | 同 | 同 | 同 | |
| MoE 主幹 28×(gate F32＋down＋up＋shared w1/w2) | 1.065 | 同 | 同 | 同 | gate 為 F32 0.176 GB |
| Dense 4×(2×12288×3072) | 0.321 | 同 | 同 | 同 | |
| **LM head 262144×3072 Q8** | **0.856** | 同 | 同 | 同 | 單一張量佔 16% |
| 路由專家 28×10×T（最壞不重疊） | 0.686 | 1.372 | 2.059 | 2.745 | |
| GDP 狀態讀寫 | 0.050 | 同 | 同 | 同 | 另 verify 寫歷史（04） |
| **合計** | **5.332** | 6.032 | 6.732 | 7.433 | 比值 1.000／1.131／1.263／1.394 |

- 實測 plain 81.12 tok/s（12.33 ms/token）→ 5.332 GB / 12.33 ms ≈ **433 GB/s 有效頻寬**（模型位元組 ÷ 實測時間）。
- **主幹佔 86%、專家只佔 13%**：這個模型與一般「專家佔大宗」的 MoE 相反。直接後果：verify 多一列只多 13% 位元組，**多列共用一次主幹讀取（DMTP verify、四槽合批）是最大的無損槓桿**；減少專家位元組的手段（專家快取、重排）收益有限。
- LM head 0.856 GB 每 token 讀一次；verify 時已被多列分攤。主幹 Q8_0 要再縮就得重新量化，會改變精度，**本輪排除**。

## D. GPU kernel 調用帳本（每次 forward）

| 部分 | 每層 dispatch | 層數 | 小計 |
|---|---|---:|---:|
| embed＋第一次 read2 | | | 2 |
| GDP：multi_gemv6、gdp_step、wo gemv、write_read | 4 | 32 | 128 |
| DSA：multi_gemv4、kv_write、[layernorm、multi_gemv2、scores、topk]（pos>2048）、attn_part、merge、wo、write_read | 6～10 | 8 | 48～80 |
| MoE：multi_gemv2（gate/down）、route2、fused s1、fused s2、up_combine、write_read（＋少量 read2） | 6 | 28 | 170 |
| Dense：gemv_act、gemv、write_read | 3 | 4 | 12 |
| LM head、argmax×2、tok_to_ids | | | 4 |
| **T=1 合計** | | | **約 396** |
| DMTP 回合（verify T=2＋MTP＋draft head＋restore＋flush） | | | **約 425** |

- 全部用**序列式 compute encoder**（`conc=false`，`nc_engine.mm:1270`），每個 dispatch 依序執行；作者註明併發 encoder 加顯式 barrier 實測較慢。
- 小型延遲型 kernel：`nc_route2_norot` 每 token 只有 1 個 32 執行緒的 threadgroup（`nc_engine.mm:2394-2403`），28 層各一次；`nc_gdp_step` 只有 24 個 threadgroup（每頭一個，`:2289-2305`），可能用不滿 GPU 核心；`nc_dsa_topk` 每個 query 只有 1 個 threadgroup（見 03）。
- 若 R1 用既有 `bench_dispatch`（`nc_engine.mm:3711`）量到相依 dispatch 間隔約 3 µs，396 個 dispatch 的空隙約 1.2 ms/token（約 10%）。這是**待實測**；只有量到才值得做 K1 融合（07）。

## E. CPU/GPU 同步帳本

| 路徑 | 每單位的同步 | CPU 編碼與 GPU 重疊？ | 位置 |
|---|---|---|---|
| Plain greedy | 每 token 一次 `waitUntilCompleted` | 是（深度 2，GPU 上串 token id） | `run_plain` 4322-4352、`submit_decode` 3460 |
| DMTP（k1，無 D-Cut） | **每回合一次，整個 CB 編完才 commit** | **否** | `run_spec_round` 3355-3364 → `run_cb` 3437-3456 |
| DMTP（D-Cut 開） | 每回合 2～3 次 | 否 | 3366-3412 |
| 取樣（temperature>0） | 每 token 一次，且要等 CPU 取樣 | **否**；也不能用 DMTP | 4430-4446 |
| Prefill | 每 chunk 一次＋MTP catch-up 一次 | 否（chunk 約 1 s，影響小） | 4247-4285 |
| Vision | 每 tile 一次（1.3 萬～9.7 萬次） | 否 | 見 01 |
| 回合結束 restore | 視需要再一次 CB | 否 | `restore_now` 4369-4373 |

等待一律用 `waitUntilCompleted`（會讓執行緒睡眠再喚醒）。Qwen4 Metal runtime 先忙等 `cb.status` 最多 20 ms 再退回睡眠（`engine/metal/src/mtl_rt.mm:1199-1208`），Nano 沒有。

## F. 暫存配置帳本（熱路徑）

| 位置 | 配置 | 頻率 | 影響 |
|---|---|---|---|
| `sample_token`（3965-4008） | `std::vector<int>(262144)`＋`vector<double>(2048)`＋partial_sort | 每個取樣 token | CPU 估數 ms/token（待實測） |
| `encode_mtp`（3016-3262） | 約 20 次 `std::string` 串接＋`std::map` 查找、兩個 `std::vector<FJob>` initializer | 每回合 | 數十 µs，低優先 |
| `run_cb`／`submit_decode` | `@autoreleasepool`、新 CB、新 encoder，每個 encoder 對全部 sec4 chunk 呼叫 `useResource`（`mark_sec4_used` 1271-1275） | 每回合／每 token | 主程序已有 residency set，屬重複工作；子槽則依賴它（05） |
| `mps_gemm`（1358-1394） | 新 `MPSMatrix`／descriptor 物件 | 每個 prefill 大矩陣 | 只在 prefill，影響小 |
| GPU 端 | 全部預先配置，decode 期間 0 次新配置 | | 良好 |

## G. 無效或重複的資料轉換

- GGUF 路徑仍設定 `XH`/旋轉輸入（`read2_off` 的 `want_h` 對 GGUF 為 0，`:2102`），已正確跳過 FWHT；未發現重複旋轉。
- 每個 GEMV 以 FP32 activations 從快取重讀，權重只讀一次；T=2～4 的 kernel（`nc_row_dot2_t<…, NT>`、`nc_moe_fused_dedup_*`）確實讓多列共用同一份權重讀取（`nc_kernels.metal:626-760`、`5332-5410`）。
- 未發現權重在 decode 期間被複製或重複解碼；量化解碼都在 kernel 內完成（量化域直接運算）。
- 載入時主幹 5.07 GiB 被 memcpy 進匿名 buffer（`load_gguf` 649-719），屬記憶體 R0 的 P3，不影響速度。
