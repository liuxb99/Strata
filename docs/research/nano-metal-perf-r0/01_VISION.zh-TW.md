# 01 Vision（Pixtral 30 層編碼器）完整路徑審查

原始碼：`engine/src/nemochonk/pack/metal/nc_pixtral_forward.mm`（178 行）、`nc_pixtral_linear.mm`（75 行）、`nc_pixtral_source.hpp`、`engine/src/nemochonk/nc_mmproj_common.hpp`、`nc_gguf.hpp`，呼叫端 `nc_engine.mm:4165-4215`、`3478-3488`。全部 @ f32a0c8（= 現役 96634f1）。

## 1. 執行路徑（逐步）

| 步驟 | 位置 | 在哪裡算 | 說明 |
|---|---|---|---|
| 讀圖、驗尺寸 | `forward.mm:88-99`（stb_image） | CPU | 解碼完整 RGB |
| 尺寸對齊 | `nc_mmproj_common.hpp:79-89` | CPU | 長邊 >1540 才縮小（ratio=max(1,長邊/1540)），兩邊**向上**對齊到 28 的倍數；不會放大小圖 |
| Bicubic 前處理 | `nc_mmproj_common.hpp:91-128` | CPU 單執行緒 | 每個輸出像素 3 色 × 16 tap |
| Patch 攤平 | `forward.mm:109-115` | CPU | N×588 浮點複製 |
| Patch embedding | `forward.mm:116` → `linear.mm` | GPU MPS FP32，逐 tile 同步 | 588→2048，16 個 tile |
| pre-LN RMSNorm | `forward.mm:118-119` | CPU | 每層也從檔案再讀一次 norm 權重（`read_tensor_f32`） |
| 2D RoPE 表 | `forward.mm:120-121` | CPU | N×128 cos/sin |
| 每層 ×30：RMSNorm | `forward.mm:126-127,133-134` | CPU | `z=x` 先整份複製 N×2048 |
| Q/K/V/O、gate/up/down | `forward.mm:128,131,135,138` → `linear.mm` | GPU MPS FP32，**每 128 個輸出通道一個 command buffer 並等待** | 每層 176 個 tile |
| 2D RoPE 套用 | `forward.mm:129-130` | CPU | Q、K 各 N×2048 |
| 注意力 | `forward.mm:14-73` | **QKᵀ 與 PV 在 GPU、softmax 在 CPU；每頭每 128 query 兩次同步** | 見第 2 節 |
| 殘差 | `forward.mm:132,139` | CPU | N×2048 加法 ×2 |
| SwiGLU | `forward.mm:136-137` | CPU，每元素一次 `std::exp` | N×6144 |
| merger 2×2 gather | `forward.mm:143-148` | CPU | M×8192 |
| patch_merger、mm.1、GELU、mm.2 | `forward.mm:150-152` | GPU MPS（逐 tile 同步）＋ CPU `erff` | |
| BF16 轉換與 img_break 插入 | `forward.mm:153-171` | CPU | |
| 影像列送入語言模型 | `nc_engine.mm:3478-3488`（`run_image_rows`） | CPU 轉 3 條寬殘差流＋同步 forward | 走一般 prefill 路徑 |

## 2. 已確認的缺陷（原始碼即證據）

### V1　注意力 softmax 在 CPU，且每個 tile 兩次同步
`forward.mm:39` 對 16 個頭迴圈；`:40-45` 每頭把 N 列 Q/K/V 用 memcpy 搬進三個 MTLBuffer；`:48` 每 128 個 query 一個 tile；`:55` 與 `:64` 的 `dispatch()` 每次新建 `MPSMatrixMultiplication`、新建 command buffer、`commit` 後 `waitUntilCompleted`（`:30-36`）；兩次之間 `:57-63` 在 CPU 上對 m×N 的分數做 `isfinite` 檢查、找最大值、`std::exp`、加總（double）、除法。

- 每張圖 CPU `exp` 次數 = 30 × 16 × N²。N=1024（448²）：5.0×10⁸；N=2000（560×700）：1.9×10⁹；N=5476（1024²→1036²）：1.44×10¹⁰；N=12100（1540²）：7.0×10¹⁰。
- 每張圖注意力同步次數 = 30 × 16 × ⌈N/128⌉ × 2：7,680／15,360／41,280／91,200。
- GPU 上 QKᵀ 與 PV 的計算量只佔全部 GPU FLOP 的一小部分；真正的時間花在 CPU 與等待。

### V2　共享 Vision 租約持有過久
`nc_engine.mm:4171` 以 `try_to_lock` 取全域 `vision_lease`（`run_multi_rid` 只建一把，`:4488`），失敗直接回 `ERR shared vision staging is busy`（上層轉成 HTTP 400）。租約一直到 `:4296` 才釋放，也就是**連同整段文字 prompt 的 prefill（`:4247-4285`）都佔著**。但編碼結果 `span.rows` 是這個請求自己的 host 向量，`run_image_rows`（`:3478`）只寫本槽的 `Sa`；編碼結束後已沒有任何共享 staging。長 prompt（例如 32K）加一張圖時，其他槽的圖片請求要被擋 20 秒以上。

### V3　Linear 逐 tile：pread＋CPU 展開＋同步
`linear.mm:28` 每次呼叫先 `newBufferWithBytes` 把整份輸入（N×K×4 B，ffn_down 時 N=5476 為 134 MB）複製一次；`:38` 每 128 個輸出通道：`:44` `read_slice`（`nc_gguf.hpp:645` → `read_raw` 的 `pread`，`:720-740`）從檔案讀 BF16；`:45` CPU 逐元素 BF16→F32；`:54` 新建 MPS 物件；`:59` `commit`＋`waitUntilCompleted`；`:62-67` CPU 對整個 m×n 結果做 `isfinite` 並逐列 memcpy 回 host。
- 每張圖固定成本（與解析度無關）：讀 3.3 GB BF16、CPU 展開 1.65×10⁹ 個權重、5,360 次同步。
- 權重每張圖都重讀重展開，沒有任何跨請求重用。

### V4　其餘逐元素都在 CPU 單執行緒
SwiGLU（`:137`，每元素 `std::exp`）每張圖 30×N×6144 次 `exp`（N=2000 時 3.7×10⁸）；RMSNorm、RoPE、殘差、`z=x` 整份複製、merger gather、GELU `erff` 全在 CPU。這些不會讓結果變對，只會變慢。

## 3. 三個實測點的擬合（`tools/nano_perf_ledger.py` 第 F 節）

假設（唯一的自由參數是 CPU `exp` 2.5 ns/次）：權重展開 1 ns/個、每次同步 CB 0.12 ms、GPU FP32 12 TFLOPS。

| 圖片 | 對齊後 | patch N | 同步 CB | CPU exp（10⁹） | 模型（孤立） | 實測 | 差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 448×448 | 448×448 | 1,024 | 13,040 | 0.69 | 5.2 s | 4.862 s | −0.4 s |
| 1024×1024 | 1036×1036 | 5,476 | 46,640 | 15.40 | 47.9 s | 48.201 s | +0.3 s |
| 560×700 | 560×700 | 2,000 | 20,720 | 2.29 | 10.5 s | 114.293 s | **+103.8 s** |

- 兩個孤立點用同一組參數都落在 ±0.4 秒內，支持「CPU softmax（大圖）＋固定權重展開與同步（小圖）」是主要成本。
- 560×700 的 patch 數比 1024² 少 2.7 倍，耗時卻多 2.4 倍，**不能用解析度解釋**。最符合的解釋是：該次編碼時有其他槽在解碼（觀測窗 running 1～4 槽，`R1-NATURAL-SOAK.zh-TW.md` 第 5、7 行），每個同步小 CB 都要排在其他槽約 12～15 ms 的文字 CB 後面；20,720 次 × 約 5 ms 等待 ≈ 104 s。這是**原始碼支持的假設**，R1 用「同圖、孤立 vs 三槽同時解碼」直接驗證。
- 1540×1540（上限）照現行程式估約 190 s（7.25×10¹⁰ 次 exp、96,560 次同步）。

## 4. 修正方案（全部可用環境變數開關，預設路徑不變）

| 步驟 | 內容 | 預估 | 精度 |
|---|---|---|---|
| V2 | 把 `image_lock.unlock()` 移到編碼迴圈結束、`ids.swap(expanded)`（`:4216`）之後 | 圖片請求互擋時間從「編碼＋整段 prefill」降為「只編碼」 | 無 |
| V1-a | softmax 改 GPU：同一個 command buffer 內 QKᵀ → `MPSMatrixSoftMax`（或 30 行的 FP32 kernel，公式與 host 相同：減最大值、exp、除總和）→ PV；一個 block 的 16 頭全部 tile 編進同一個 CB，最後只等一次 | 1024²：去掉約 36 s CPU exp 與約 5 s 同步；N 越大效益越大 | FP32 不變；host 用 double 加總、GPU 用 float，差在 ulp 級 |
| V1-b | Q/K/V 不再逐頭複製：`MPSMatrixDescriptor` 用 rowBytes=2048×4、offset=h×128×4 直接取頭的視圖 | 省 30×16×3×N×512 B 的 memcpy | 無 |
| V3 | mmproj 以 `PROT_READ, MAP_SHARED` 映射並 NoCopy 包成 MTLBuffer（同主模型 R1 作法）；GPU kernel 把 BF16 tile 精確擴成 F32（只是左移 16 位）；一個 linear 的全部 tile 在同一 CB；結果直接寫 GPU 上的 N×n 緩衝；`isfinite` 改成最後一次 GPU 歸約 | 每張圖省 3.3 GB pread、1.65×10⁹ 次 CPU 展開、5,360 次同步 | BF16→F32 精確 |
| V4 | 把 RMSNorm、2D RoPE、SiLU×up、殘差、merger gather、GELU 改成 GPU kernel（可直接參考 `engine/metal/src/engine/msl/ds4_vision.metal` 的 `dv_rmsnorm`、`dv_qkv_rope`、`dv_silu_mul`、`dv_unfold`、`dv_add_rows`，改成 FP32 版本）；activations 全程留在 GPU，一個 block 一個 CB | 再省數秒 CPU，且整張圖只剩約 30～40 次同步 | 維持 FP32 |
| V6（閘門） | 矩陣乘改 FP16/BF16 matrix 單元、flash-attention 式融合注意力 | 再 2～4 倍 | 會改數值，需使用者同意與品質閘門 |

完成 V1～V4 後，同步次數從 1.3 萬～9.7 萬降到約 40 次，競爭放大效應（560×700 的 +104 s）也隨之消失，因為不再有上萬次排隊。粗估孤立耗時：448² 約 1 s、1024² 約 3～5 s、1540² 約 10～15 s（GPU FP32 計算量約 3.6／25／76 TFLOP、以 12 TFLOPS 估算，未實測）。

## 5. 記憶體

- 現況每次編碼的 host 匿名峰值由 `nc_pixtral_forward_plan`（`forward.hpp:12-25`）估：1036² 約 0.95 GB；另有 mmproj 3.3 GB 進入檔案快取（乾淨頁，Reclaim 可回收）。
- V3/V4 改 GPU 常駐後，activations 改為 MTLBuffer；建議從「prefill 共用工作區」（記憶體 R0 的 P1）租用，因為 Vision 編碼與 prefill 本來就在同一把租約下依序執行，**不需要新增常駐配置**；編碼完立即歸還。
- mmproj 改 NoCopy 唯讀映射後，頁面仍是同一份檔案快取，不會出現第二份；與主模型 R1 一樣要驗 dirty=0。

## 6. 實機 A/B（交小豆）

1. 固定圖片組：448²、560×700、1024²、1540²（同一批檔案、同 SHA）。
2. A=現役 96634f1，B=候選（`NC_VISION_GPU=1` 之類開關，預設關）。同 binary 同 metallib。
3. 每張圖兩種條件：(a) 只有這一個請求；(b) 另外三槽同時做固定長度文字解碼。
4. 記錄：編碼秒數（`[metal pixtral] ... encoded in`）、同步 CB 數（加一個計數器）、CPU 時間（`getrusage`）、GPU 時間（CB 的 `GPUEndTime−GPUStartTime` 加總）、host 峰值、Metal `currentAllocatedSize` 前後。
5. 正確性：A/B 的 BF16 影像嵌入逐元素比較（最大絕對差、cos），再用同 prompt greedy 解碼比對輸出 token；V1～V4 目標 cos ≥ 0.99999 且輸出 token 相同。
6. 併發：兩個圖片請求同時送，記錄第二個是否還收到 busy、等待多久（V2 前後對照）。
