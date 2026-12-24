# 06 對照上游 CUDA、Qwen4 Metal 與 DS4 Vision

## A. 上游狀態（git 讀取，2026-12-24）

- `Niko1221/Strata` main 仍為 `b931c306`（2026-12-23 20:05 +0100），本地 Nano 基底即此版；`engine/src/nemochonk/pack/metal` 之後沒有新提交。
- 上游 Nano Metal 的效能相關歷史（`git log upstream/main -- engine/src/nemochonk/pack/metal`）：
  - `d4bf98fe` codec 專用 GEMV、routed＋shared MoE 融合；`1d388645` serve 內 DMTP5（greedy、無損）與 plain pipeline；`6b10b3ce` verify T≤2 融合 MoE、32 分割 decode attention；`645e4c0d` 每 simdgroup 兩列、下一 block shortcut read 併入 write；`8d6f749a`／`6f2179d9`／`204eb9e1` prefill 8-lane GDP scan、tensor-op 專家 GEMM；`b184be3c` Fast Partial-MTP（INT8 ring、2-bit proxy head、Hot-64）；`e5e4575e` 零配置 FastLayer encoder、**k=2 預設**；`8b9c89c0` 決定性 DSA top-k；`01e9652f` SCORES 上限、demand-zero KV；`ab73e9fe`（#10564）工作集降階；`bd1947fd` GGUF loader 與 IQ* kernel；`56f7b0c8`／`f3c54335` M1 修正。
  - 沒有任何一筆處理：Vision（上游 Metal 無 Pixtral，Vision 是本地新增）、取樣路徑、多槽、keep-alive、長上下文 topk 並行化。
- Issues/PR 網頁本環境讀不到，只能從提交訊息引用的編號（#10360、#10564、#10643、#10644）判斷。

## B. 上游 CUDA（`engine/src/nemochonk/ncx/`）已有、Nano Metal 沒有

| 技術 | CUDA 位置 | Metal 現況 | 可移植性 | 對應問題 |
|---|---|---|---|---|
| GPU 取樣候選過濾 | `ncx_serve.inc:345-388`（`ncx_sample_gpu_ptr`） | CPU 掃 262,144＋partial_sort | 高；可重用 `nc_dsa_topk` | S2 |
| 無損取樣投機（Target Direct Sample Match） | `ncx_serve.inc:828-835`、`ncx_spec2.inc` | 取樣請求不用 DMTP | 高 | S2 |
| 多草稿來源（PRED 預測輸出、LOOK 前文查找、MTP 鏈）與成本選擇 | `ncx_spec2.inc:1-14`、`SuffixDrafter` 33 行起 | 只有 MTP | 中；LOOK 對程式碼/JSON/工具呼叫有效且零模型成本 | S6（07） |
| zero ssm_hist（commit 時重算 GDP 狀態） | `ncx_spec2.inc:16-32` | 每列寫歷史＋拒絕時複製 | 中 | S5 |
| CUDA Graph 重播分段 | `nc_engine.cu:410,670-692`；`ncx_main.cu:1556` | 每回合重新編碼約 425 個 dispatch | Metal 對應為 `MTLIndirectCommandBuffer` 或 Metal 4 command 重用，成本高 | K4（07） |
| GEMV＋寬殘差寫入融合（sp-trunk） | `ncx_kernels.cu:1092,1195`、`ncx_main.cu:1226` | GEMV 與 `nc_write_read` 分開 | 中；需處理下一個 read 的 RMS 全域歸約 | K1 |
| GPU Vision（cuBLAS＋GPU softmax/RoPE/SwiGLU/unfold） | `ncx_vision.cu:74-192` | CPU softmax、逐 tile 同步 | 高 | V1、V3、V4 |
| 連續批次／跨請求 | `ncx_serve.inc`（多 row） | 每槽獨立 queue | 低（架構） | M1 |

## C. Qwen4 Metal runtime（`engine/metal/src/mtl_rt.mm`）已有、Nano 沒有

| 技術 | 位置 | 對 Nano 的意義 |
|---|---|---|
| GPU keep-alive（#6078，M5 Max 實測 155 → 440 ms） | `mtl_rt.mm:79-89` | 工具回合後 TTFT（M3） |
| 忙等再睡眠的 `wait_spin` | `mtl_rt.mm:1199-1208` | 每回合省喚醒延遲（S1） |
| 延遲 command buffer 合併與 `MTLSharedEvent` 串接、untracked buffer | `mtl_rt.mm:54-63,510-516` | 減少 hazard 追蹤成本（K3） |
| `MTLBinaryArchive` PSO 快取 | `mtl_rt.mm:68-73,645-660` | 縮短 READY（Nano READY 7.3 s 含校準） |
| 權重唯讀共享映射 | `gguf_lite.cpp:58-73` | Nano R1 已補上 |

## D. DS4 Vision Metal（`engine/metal/src/engine/msl/ds4_vision.metal`）

已有整套 GPU 常駐 Vision kernel：`dv_patchify`、`dv_add_rows`、`dv_rmsnorm`、`dv_qkv_rope`、`dv_attn`（online softmax，每 query×頭一個 TG）、`dv_silu_mul`、`dv_unfold`、`dv_bias_act`、`dv_bf16_gemm`（直接讀 BF16 權重）。結構與 Pixtral 相同（patch→RMSNorm→2D RoPE→注意力→SwiGLU→2×2 merger→GELU 投影），可以直接拿來改成 Pixtral 版的 FP32 elementwise kernel；矩陣乘法建議仍用 MPS FP32（比 `dv_bf16_gemm` 的樸素 32×32 tile 快得多），或在閘門通過後改 matrix 單元。

## E. Apple Metal 能力（以 SDK 名稱為準，本環境未抓文件頁）

- `MPSMatrixSoftMax`：同 CB 內對矩陣列做 softmax，可直接取代 Vision 的 CPU softmax（V1）。
- `MTLResidencySet`（macOS 15+）：Nano owner 已用；子槽未加（M2）。
- `MTLIndirectCommandBuffer`／Metal 4 command buffer 與 argument table：可把固定的 decode 圖預先錄好、只改 position 參數重播，對應 CUDA Graph（K4，高成本）。
- Metal 4 tensor ops（`MetalPerformancePrimitives`，Nano 的 `nc_expert_gemm_mpp_*` 已用，M5 的 GPU neural accelerators 由此使用）：可延伸到 prefill dense GEMM 與 Vision（閘門）。
- 命令緩衝 `status` 輪詢：`wait_spin` 的基礎。
