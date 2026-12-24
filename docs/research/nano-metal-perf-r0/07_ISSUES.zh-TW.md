# 07 問題清單（依效益 × 可信度 × 成本排序）

狀態：**確認**＝原始碼即可證明行為；**假設**＝原始碼支持、影響需實測；**待測**＝需要計數器才能判斷。行號皆指 f32a0c8（= 現役 96634f1）。所有修正預設關閉（環境變數開關），預設路徑位元相同，符合 `.github/CONTRIBUTING.md` 的要求。

---

### V1　Vision 注意力 softmax 在 CPU、每 tile 兩次同步｜確認｜優先 1
- **位置**：`nc_pixtral_forward.mm:14-73`（迴圈 39、48；同步 30-36；CPU softmax 57-63；逐頭複製 40-45）。
- **根因**：GPU 只做兩次矩陣乘，中間的 softmax 搬回 CPU 單執行緒做，所以每個 tile 都要等 GPU 結束。
- **觸發**：每張圖；成本 ∝ 30×16×N²。
- **效益（模型）**：1024² 從 48.2 s 去掉約 36 s CPU exp 與約 5 s 同步；1540² 從估 190 s 降到十餘秒等級。
- **修改**：同一 CB 內 QKᵀ → `MPSMatrixSoftMax`（或等價 FP32 kernel）→ PV；16 頭全部 tile 一次編碼一次等待；Q/K/V 用 rowBytes＋offset 視圖。
- **風險**：FP32 不變，host 以 double 加總、GPU 以 float，ulp 級差；需驗嵌入 cos 與下游輸出。
- **A/B**：`01_VISION` 第 6 節。

### V2　Vision 租約持有到 prefill 結束｜確認｜優先 2
- **位置**：取得 `nc_engine.mm:4171`，釋放 `:4296`；編碼結束在 `:4216`。
- **根因**：租約範圍包住了不需要共享 staging 的文字 prefill。
- **觸發**：任一圖片請求的 prompt 較長時，其他槽的圖片請求在整段 prefill 期間都收到 busy（HTTP 400）。
- **效益**：被擋時間縮短為只剩編碼時間。
- **修改**：`ids.swap(expanded)` 之後立即 `image_lock.unlock()`；與小豆正在做的排隊機制合併。
- **風險**：需確認編碼後沒有共享 GPU 物件被使用（`run_image_rows` 只用本槽 `Sa`，`span.rows` 為本請求 host 向量）。
- **A/B**：A 槽送「32K 文字＋1 圖」，0.5 s 後 B 槽送一張圖；比較 B 是否 busy、B 完成時間。

### V3　Vision linear 逐 tile pread＋CPU 展開＋同步｜確認｜優先 3
- **位置**：`nc_pixtral_linear.mm:28`（整份輸入複製）、`38-69`（tile 迴圈、44 pread、45 展開、54 新 MPS 物件、59 同步、62-67 CPU 檢查與複製）；`nc_gguf.hpp:720-740` pread。
- **根因**：權重留在檔案、每張圖重讀；為了只用 FP32 MPS 而在 CPU 展開。
- **觸發**：每張圖固定 3.3 GB 讀取、1.65×10⁹ 次展開、5,360 次同步。
- **效益（模型）**：孤立約 1.6～2.3 s／圖，競爭下更多（每次同步都要排隊）。
- **修改**：mmproj `PROT_READ, MAP_SHARED`＋NoCopy；GPU kernel 擴 BF16→F32 tile（精確）；整個 linear 一個 CB；`isfinite` 改最後一次歸約。
- **風險**：無精度變化；需驗映射 dirty=0（同 R1）。

### S1　DMTP 回合整包編碼後才送、睡眠等待｜確認（效益待測）｜優先 4
- **位置**：`nc_engine.mm:3355-3364`（回合）、`3437-3456`（`run_cb`）；serve 迴圈 4374-4412。
- **根因**：每回合約 425 個 dispatch 在 CPU 上全部編完才 commit，GPU 空等；等待用 `waitUntilCompleted`。
- **觸發**：所有 greedy DMTP 解碼。
- **效益（模型）**：回合省 0.8 ms → 107.7 → 113.9 tok/s；省 0.5 ms → 約 111.5。
- **修改**：回合拆成 3～4 個 CB 邊編邊 commit；改忙等（移植 `mtl_rt.mm:1199-1208`）。
- **風險**：無（同 queue 依序執行、同 kernel 同順序）；需驗 token 逐位元相同。
- **A/B**：`NC_SERVE_STATS=1` 的 ms/round；每回合記錄 commit、`GPUStartTime`、`GPUEndTime`、返回時刻。

### V4　Vision 逐元素運算在 CPU｜確認｜優先 5
- **位置**：`nc_pixtral_forward.mm:119,127,129-130,132,134,137,139,146-147,151`；`nc_mmproj_common.hpp:91-128`（bicubic）。
- **效益**：每張圖省 30×N×6144 次 exp（N=2000 為 3.7×10⁸）與數 GB memcpy；全部 GPU 常駐後同步只剩約 40 次。
- **修改**：參考 `ds4_vision.metal`（`dv_rmsnorm`、`dv_qkv_rope`、`dv_silu_mul`、`dv_unfold`、`dv_add_rows`）寫 FP32 版。
- **風險**：FP32 不變。

### S2　取樣請求無 pipeline、無 DMTP、CPU 全詞表排序｜確認｜優先 6
- **位置**：`nc_engine.mm:3965-4008`（`sample_token`）、`4430-4446`（取樣迴圈）、`4234`（`use_spec` 需 greedy）。
- **效益（估計，待測）**：CPU 取樣數 ms/token；GPU 候選過濾＋pipeline 估 +15～40%；Target Direct Sample Match 再依 α 增加。
- **修改**：先做 GPU top-2048（重用 `nc_dsa_topk` 或移植 `ncx_sample_gpu_ptr`），CPU 只處理 2048 個候選且用同一套排序；再移植 `ncx_spec2.inc` 的無損取樣投機。
- **風險**：候選集合相同時取樣結果逐位元相同；無損投機也保證與 plain 取樣逐 token 相同。

### S3　草稿詞表覆蓋率｜假設｜優先 7
- **位置**：`nc_engine.mm:2664-2669`（PROXY 常數）、`2842-2873`（基底詞表）、`2925-2965`（動態列）。
- **根因**：草稿只能從 16,896 個 id 中挑；目標 token 在詞表外時必定失敗。
- **效益（模型）**：α 0.577→0.65 為 112.7 tok/s，→0.70 為 116.1 tok/s。
- **修改**：先量「詞表外比例」；必要時把基底擴到 32K 或依語言挑選（多 13 MB 2-bit 碼）。
- **風險**：輸出不變；只有接受率改變。

### D1　長上下文 indexer 與單 TG top-k｜確認（影響待測）｜優先 8
- **位置**：`nc_kernels.metal:1364-1393`（scores）、`1414-1485`（topk：1 TG、4 輪、非合併壓縮）；呼叫 `nc_engine.mm:2324-2337`。
- **效益（模型）**：256K 時每 token +0.596 GB 與估 0.8～2 ms 單核 topk；修正後長上下文 decode 估 +10～20%。
- **修改**：多 TG radix select（位置穩定壓縮）、第一輪直方圖併入 scores、key 存成 uint、verify 多列共用 ikc 讀取。
- **風險**：SEL 位元相同，可用「SEL 全等」做單元驗證。

### M1　四槽不合批｜確認｜優先 9（高成本）
- **位置**：`nc_engine.mm:4464-4535`、`3569-3640`；實測 `FINAL-RESULT` 11-14 行。
- **效益（模型）**：四路總吞吐上限約 2.5～2.8 倍。
- **修改**：跨槽 row batch decode；需每列 position、GDP state、KV/SEL 獨立。
- **風險**：需先證明列不變性；改變 `device_row_batch=0` 合約，須使用者同意。

### P1　Prefill indexer 純量打分與多輪 topk｜假設｜優先 10
- **位置**：`nc_engine.mm:1739-1772`、`nc_kernels.metal:1364-1485`。
- **效益**：256K 超線性 44.5 s 的主要候選來源；D1 的無損修正同時適用；matrix 單元打分需閘門。

### P2　TMAX 2048 的 prefill 代價｜假設
- 32K：16.9 s（TMAX 4096、FP16、單槽）vs 20.5 s（TMAX 2048、Q4、四槽）。需 2×2 A/B 拆開 TMAX 與 Q4。若 P1 共用工作區落地，該工作區可用 4096 而不增加四槽總記憶體。

### M2　子槽 queue 無 residency set｜確認（影響待測）
- **位置**：`nc_engine.mm:3585`（新 queue）、`917-920`／`1064-1067`（只有 owner 加）、`1178`、`1271-1275`。
- **修改**：子槽 queue `addResidencySet:` owner 的 set，並為子槽 buffer 建 set。成本極小。
- **A/B**：同請求只送 slot 0 vs 只送 slot 3。

### M3　沒有 GPU keep-alive｜確認（Qwen4 已實測）
- **位置**：`nc_engine.mm` 無對應；參考 `engine/metal/src/mtl_rt.mm:79-89`。
- **效益**：工具回合間隔 2～4 s 後的 TTFT，Qwen4 在 M5 Max 量到 155 → 440 ms。
- **風險**：視窗內配置保持 wired；沿用「壓力升高即停」。與 H3 共存需短視窗。

### S4　k 值與 D-Cut｜待測
- 模型：k2 只 +2～4%、k3 變慢；D-Cut 每回合多 1～2 次同步。先做 S1、S3 再量。

### S5　GDP 歷史全寫與回滾複製｜確認（收益以記憶體為主）
- **位置**：`nc_kernels.metal:2531-2539`、`3166-3185`；`nc_engine.mm:2833-2834`。
- **修改**：最後一列不寫歷史；或移植 CUDA zero ssm_hist。每槽省最多 241.5 MiB。

### S6　只有 MTP 一種草稿來源｜假設
- 上游 CUDA 有 LOOK（前文查找）與 PRED（預測輸出），對程式碼、JSON、工具呼叫、引用文字可零成本提供長草稿（`ncx_spec2.inc:9-14`、`SuffixDrafter`）。Metal 的 verify 已支援 T≤4，移植成本中等。

### K1　小型 dispatch 與融合｜待測
- 每 token 約 396 個 dispatch（序列 encoder）。候選：`nc_route2_norot`（1 個 32 執行緒 TG，28 次/token）併入 s1 kernel 前段（每 TG 自算 top-10，結果相同）；argmax 兩段合一；embed＋第一次 read2 合一。先用 `bench_dispatch`（`nc_engine.mm:3711`）量相依 dispatch 間隔，≥3 µs 才做。

### K2　`nc_gdp_step` 只用 24 個 TG｜待測
- **位置**：`nc_engine.mm:2289-2305`、`nc_kernels.metal:2442-2558`。狀態矩陣各列彼此獨立，可把每頭的列分到 2～4 個 TG（各自重算該頭的卷積與正規化），結果位元相同。先用 `NC_PROF=1` 看每層時間。

### K3　每 encoder 對全部專家 chunk `useResource`｜確認（影響小）
- **位置**：`nc_engine.mm:1271-1275`。owner 已有 residency set 時屬重複；子槽目前依賴它（M2 修好後可移除）。

### K4　每回合重新編碼完整 decode 圖｜假設（高成本）
- CUDA 用 Graph 重播；Metal 可用 `MTLIndirectCommandBuffer` 或 Metal 4 預錄，只改 position。S1 做完後若 CPU 編碼仍佔回合 >5% 才值得。

### L1　主幹 Q8_0 是 decode 頻寬主項｜確認（不列修正）
- 每 token 4.58 GB（86%），LM head 0.856 GB（16%）。重新量化會改精度，依使用者要求不做；唯一無損槓桿是多列分攤（S1/S3 之後的 DMTP、M1）。R1 先量裝置峰值頻寬與各 GEMV 實際 GB/s，判斷 kernel 是否還有效率空間。

### L2　Prefill dense GEMM 先解碼成 FP16 再給 MPS｜假設（影響小）
- **位置**：`nc_engine.mm:1358-1394`。每 chunk 約多 13 GB 流量（約 2～4%）。可改 tensor-op 直接讀量化權重（專家已如此）。
