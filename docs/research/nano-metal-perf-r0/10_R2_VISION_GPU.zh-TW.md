# 10 R2：Metal Vision 高效率運算研究

性質：**理論與設計，未實測**。延遲數字由 `tools/nano_vision_model.py` 產生（輸出在 `vision_model_output.txt`），其中 FP32 14 TFLOPS、FP16 50 TFLOPS、頻寬 614 GB/s × 0.7 都是**假設值**（614 GB/s 是 Apple 規格頁的 M5 Max 40 核 GPU 數字，其他未查證），R1-0 量完要換成實測值。R1 的 V1/V2（GPU softmax、租約提前釋放）由小豆負責，本文不重做，只把它當作基準之一。

## A. 現況與各設計的同步次數、計算量、理論延遲

| 圖片（對齊後 N） | 線性層 TFLOP | 注意力 TFLOP | 現況（R0 擬合） | R1：只做 V1 | R2-A：全 GPU、FP32 MPS | R2-C：FP16/BF16 matrix 單元（閘門） |
|---|---:|---:|---:|---:|---:|---:|
| 448² (1,024) | 3.4 | 0.3 | 5.2 s／13,040 次同步 | 3.0 s／5,390 | 0.26 s／31 | 0.08 s／31 |
| 560×700 (2,000) | 6.6 | 1.0 | 10.4 s（實測 114.3）／20,720 | 3.8 s／5,390 | 0.54 s／31 | 0.15 s／31 |
| 1024² (5,476) | 18.0 | 7.4 | 47.6 s（實測 48.2）／46,640 | 6.6 s／5,390 | 1.8 s／31 | 0.5 s／31 |
| 1540² (12,100) | 39.8 | 36.0 | 約 200 s／96,560 | 13.3 s／5,390 | 5.4 s／31 | 1.5 s／31 |

讀法：
- 只做 V1 後，剩下的大頭是 **linear 的 5,360 次逐 tile 同步與 CPU BF16 展開（約 1.6 s 固定）以及 CPU SwiGLU**；因此 R2 的第一優先是把 linear 與逐元素全部搬上 GPU（R2-A）。
- R2-A 在這組假設下是**計算受限**（FP32 GEMM），不是頻寬受限；權重 3.37 GB、activations 讀寫數 GB 都遠小於計算時間對應的流量。
- FP32 的理論下限就是 R2-A。要再快 3～4 倍只能用 FP16/BF16 matrix 單元（M5 每個 GPU 核心的 Neural Accelerator，Metal 4 tensor ops／MLX 的 NAX 路徑），這會改數值，屬 U-PR-2（R5 會分開分析）。

## B. 目標資料流（R2-A，精度與現行相同）

全部在一個 queue、activations 全程留在 GPU，CPU 只做圖片解碼、提交與最後一次讀回：

1. CHW 上傳 → `patchify` kernel（N×588）→ patch GEMM（MPS FP32；權重本來就是 F32，NoCopy 唯讀映射）→ RMSNorm kernel。
2. 每層：RMSNorm → Q/K/V 三個 MPS GEMM → **RoPE kernel 同時把 Q/K/V 轉成 head-major [16, N, 128]** → 注意力 → wo GEMM → 殘差 kernel → RMSNorm → gate/up GEMM → SiLU×up 原地 kernel → down GEMM → 殘差 kernel。
3. 結尾：RMSNorm → 2×2 unfold kernel → merger/mm.1 GEMM → GELU kernel → mm.2 GEMM → BF16 捨入＋插入 img_break 的 kernel → 一次讀回 host。
4. BF16 權重：MPS FP32 需要 F32 輸入。每個 GEMM 前用一個 GPU kernel 把 BF16 精確擴成 F32 寫進 tile ring（2～4 個 128×K 或更大的區塊），同一 CB 內與 GEMM 交錯；多出的流量每張圖約 16 GB，約 40 ms，可忽略。權重不常駐 F32（6.6 GB 太大）。
5. 注意力兩種做法：
   - **A1（最小改動）**：head-major 之後每頭的 Q/K/V 是連續矩陣，可用 MPS 的 batch 介面（或同一 CB 連續編 16 次）做 `S=QKᵀ`（128 query × N 一塊，scale 放在 alpha）→ `MPSMatrixSoftMax` → `O=PV`，全部在同一 CB。分數 tile 只有 128×N×4 B（1540² 為 6.2 MB），不需要 N×N（586 MB/頭）。
   - **A2（融合）**：移植 MLX `steel_attention` 的 FP32、D=128（bq=32、bk=16）版本（MIT 授權；`mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.metal` 第 20、29 行實例化 float32 128×128）。online softmax、不落地分數矩陣；在本模型下延遲與 A1 相同（計算受限），好處是少寫讀分數與少一個 kernel。
6. 同步：每層一個 CB、提交後不等；取消／准入檢查在 CPU 提交每一層之前做（讀 `lq.take_stop()` 與壓力），不需要等 GPU。整張圖只在結尾等一次。

## C. Vision 與文字解碼互不阻塞、逐槽公平（設計）

問題：R2-A 之後，一張 1540² 圖約 5 秒的 GPU 工作。如果一次送出，大型 GEMM 會占滿所有 GPU 核心，其他三槽每 token 約 13～15 ms 的 CB 只能等，等於文字解碼暫停數秒；反過來，現在的 560×700 案例則是 Vision 的上萬個小 CB 排在文字後面。

同樣的情況也發生在**長 prompt 的 prefill**：一個 2048-token chunk 是一個約 1.3 秒的 CB（`run` 3492-3511），其他槽 decode 期間會被卡住（推論，待測）。

建議做法（程式結構上只需要一個跨槽共用物件）：
1. **切片**：Vision 每個 CB 的 GPU 工作限在約 5 ms（大 GEMM 沿 N 方向切列塊）；prefill 在其他槽有 decode 時改用較小 chunk（例如 256～512 token），沒有其他槽時維持 TMAX。
2. **在途上限**：Vision／prefill 同時最多 1 個 CB 在 GPU 上。
3. **公平配額**：`run_multi_rid`（4464）已有共用 mutex 與每槽執行緒；加一個 `GpuShare` 物件，以各 CB 的 `GPUEndTime−GPUStartTime` 累計每個槽（Vision 編碼算成發起請求那個槽）的 GPU 時間，下一片 Vision／prefill 只在它的累計時間不超過「1/活躍槽數」時才提交，否則等一個 decode 回合完成的事件（`MTLSharedEvent` 或 completion handler）。
4. 只有一個請求時完全不切片、不等待，維持最快。
5. 預期：三槽解碼＋一張圖時，Vision 拿到約 1/4 GPU（R2-A 的 1540² 約 20 秒，448² 約 1 秒），三槽解碼速度降到原本約 3/4，而不是停頓數秒或讓 Vision 排隊一百多秒。這是排程模型，需實測。

## D. 記憶體（不新增常駐配置）

- 工作集（FP32）約 4·N·(10·2048 + 4·6144) B 的上限再加分數 tile：N=12,100 時約 1.2 GB，可透過原地 SiLU、Q/K/V 共用緩衝壓到約 0.9 GB；N=2,000 時約 0.2 GB。
- 建議從記憶體 R0 的 P1「共用 prefill 工作區」租用（Vision 編碼與 prefill 本來就依序執行），編碼完就歸還；在 P1 落地前，則用一次配置、編碼後釋放的 MTLBuffer，並把大小列入 Monitor 的 Vision 准入。
- mmproj 改唯讀共享映射後是乾淨檔案頁，Reclaim 可回收，與主模型 R1 同一套驗收（dirty=0）。

## E. 與成熟實作的對照

| 實作 | 注意力 | 線性層 | 同步 | 精度 |
|---|---|---|---|---|
| Nano Metal 現況 | MPS QKᵀ／**CPU softmax**／MPS PV，逐頭逐 tile | MPS FP32，**CPU 展開 BF16**，逐 tile | 每張圖 1.3 萬～9.7 萬次 | FP32 |
| 上游 CUDA `ncx_vision.cu:404-428` | cuBLAS strided batched（數頭一批）＋GPU `k_softmax` | cuBLAS，權重常駐 VRAM | 每個階段一次 | BF16（參考數值）或 FP32 precise |
| llama.cpp `tools/mtmd/models/pixtral.cpp` | ggml 圖全在 GPU，可走 `kernel_flash_attn_ext_tensor`（`fa_tensor.metal`，Metal 4 tensor） | `ggml_mul_mat`，`build_mm` 設 `GGML_PREC_BF16` 累加 | 整張圖一個 graph | 以 BF16 為主 |
| MLX `scaled_dot_product_attention.cpp` | `steel_attention`（含 float32 D=128）；M5 上 NAX 路徑只在 fp16/bf16 或開 TF32 時使用（31-40、460-463 行） | steel GEMM／NAX | 非同步 graph | FP32 可選 |
| Strata DS4 Metal `ds4_vision.metal` | `dv_attn` online softmax，每 query×頭一個 TG | `dv_bf16_gemm` 直接讀 BF16（樸素 32×32） | 少量 CB | BF16 activations |

可直接採用：CUDA 的「批次 GEMM＋GPU softmax、每階段一次同步」流程；MLX 的 FP32 融合注意力；DS4 的逐元素 kernel 結構（改 FP32）。不採用：llama.cpp／DS4 的 BF16 activations（會改數值，歸 U-PR-2）。

## F. 實機驗收設計（R2 實作後）

1. 固定圖片組（448²、560×700、1024²、1540²），A＝小豆 R1 後版本，B＝R2-A（開關預設關）。
2. 孤立：編碼秒數、同步次數、GPU 忙碌時間、峰值工作集。目標：B 的 1024² ≤3 s、1540² ≤8 s（以實測 FP32 吞吐重算目標）。
3. 正確性：B 與 A 的 BF16 嵌入逐元素比較（cos ≥0.99999、最大絕對差記錄），同 prompt greedy 輸出相同。
4. 公平：三槽固定長度解碼＋一張 1540² 圖，記錄 Vision 秒數、三槽在編碼期間的 tok/s 與最大單 token 延遲；對照不開 `GpuShare` 的版本。
5. Prefill 干擾：一槽 decode、另一槽送 32K prompt，記錄 decode 槽的最大 token 間隔（開／關切片）。
