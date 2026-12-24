# 03 Prefill、DSA indexer、Q4 KV 與長上下文

## A. 實測錨點

| 輸入 tokens | prefill 秒 | tok/s | 依 32K 速率的線性部分 | 超出 | 來源 |
|---:|---:|---:|---:|---:|---|
| 32,606 | 16.89 | 1,931 | 16.9 | 0.0 | `docs/nano-r1/02_MAC_NATIVE_IQ3_ACCEPTANCE` 表（TMAX 預設 4096、FP16 KV、單槽） |
| 65,366 | 34.35 | 1,903 | 33.9 | 0.5 | 同上 |
| 130,916 | 75.97 | 1,723 | 67.8 | 8.2 | 同上 |
| 261,986 | 180.22 | 1,454 | 135.7 | **44.5** | 同上 |
| 32,596 | 20.47（TTFT） | 1,592 | | | `FINAL-RESULT` 表（現役：TMAX 2048、Q4 KV、四槽） |
| 130,906 | 87.45（TTFT） | 1,497 | | | 同上 |

## B. D1/P1：indexer 打分與 top-2048 的成本（原始碼確認，影響待實測）

- `fast_dsa`／`encode_dsa` 在 `pos0+T>2048` 後每層都執行 `nc_dsa_scores`＋`nc_dsa_topk`（`nc_engine.mm:2324-2337`、`1739-1772`）。
- `nc_dsa_scores`（`nc_kernels.metal:1364-1393`）：對**每個 query、每個已存在的 key** 讀 128 維 FP16 indexer K（256 B），4 頭純量 FP32 乘加，寫一個 float 分數。沒有用 simdgroup matrix；T 個 query 各自重讀同一列 ikc。
- `nc_dsa_topk`（`:1414-1485`）：**每個 query 只有 1 個 threadgroup（1024 執行緒）**；4 輪 8-bit radix 直方圖，每輪讀完 n 個分數；最後壓縮階段每個執行緒讀自己連續的一段（`begin=tid*chunk`），同一 simdgroup 的 32 個讀取落在 32 條不同快取線上（非合併讀），再讀第二次寫出索引。
- **Decode（T=1）**：256K 時每 token 每層讀 64 MiB ikc、寫 1 MiB 分數、topk 再讀約 6 MiB。帳本：256K 比 4K 多 0.596 GB/token（+11%）。另外 topk 只用 1 個 GPU 核心串行跑完 6 輪，估每層 0.1～0.25 ms，8 層 0.8～2 ms/token（**待實測**）。兩者合計，256K 時 plain decode 可能從 81 tok/s 掉到約 65 tok/s；目前沒有任何「長上下文 decode tok/s」的實測。
- **Prefill**：分數表最多 256 個 query × maxctx（256 MiB，超過快取）；全段 prefill 的打分＋topk 流量約 Σn²/2 × 8 層 × 28 B，256K 時約 7.7 TB，加上純量打分的計算，與實測 44.5 s 超線性部分同量級（推論）。

### 無損修正（選取集合與順序位元相同）
1. topk 改多 threadgroup：每個 TG 負責一段 key 做區域直方圖，裝置端合併，再各段依前綴和做位置穩定壓縮；輸出索引與現行完全相同（現行即以位置順序挑等值者）。
2. 第一輪直方圖併入 `nc_dsa_scores`（寫分數時順手 atomic 累加最高 8 位），省一整輪讀取；分數直接存成可比較的 uint key，省掉 4 次 `nc_f2key`。
3. verify T≤4 時，`nc_dsa_scores` 一個 TG 讀一列 ikc 同時算所有 query，ikc 讀取量除以 T。
4. （閘門）prefill 打分改 matrix 單元：累加順序改變可能讓邊界附近分數相同的 key 換位，需以「SEL 重疊率 ≥99.9%＋needle/長文品質」閘門驗收。

## C. P2：TMAX 2048 與 4096（原始碼支持的假設）

- 現役為記憶體把 `NC_TMAX` 設 2048（`nc_engine.mm:290` 預設 4096）。每槽 prefill 暫存與 TMAX 成正比，四槽各一份。
- 同 32K 輸入：驗收版（TMAX 4096、FP16 KV、單槽）16.9 s，現役（TMAX 2048、Q4 KV、四槽）20.5 s，慢約 21%。可能來源：MoE 分組 GEMM 每 chunk 的 token 數減半（每個專家分到的列數減半，tensor-op tile 填不滿）、chunk 數加倍、Q4 KV 寫入／讀取的解碼成本。三者混在一起，需 2×2 A/B 拆開。
- 若記憶體 R0 的 P1（四槽共用一份 prefill 工作區）落地，那一份工作區可以用 TMAX 4096 而不增加四槽總記憶體：一槽 prefill 時獨占，其他槽 decode 只需 T≤4 的小暫存。

## D. Q4 KV

- `nc_q4_dsa_attn_part` 只讀 2048 個被選中的 K/V 列（144 B/列）；每 token 每層約 0.56 MiB，對頻寬影響極小。
- Q4 KV 的主要價值是記憶體（每槽 −1.44 GiB）；目前看不到它在 decode 造成可量的速度損失。接受率從 FP16 的 54.7% 變成 47.3%（`Q4-KV-MAC-DEPLOYMENT` 第 20 行）是不同生成內容的結果，作者已註明不可比。R1 應用同一組題目、greedy、FP16 vs Q4 量 α 才能判斷 Q4 是否影響草稿接受。
- indexer K 仍是 FP16（256 B/列）並且每 token 全讀，是長上下文 decode 的頻寬主項；改 INT8/FP8 會改變選取，需閘門。

## E. Prefill 其他觀察

- 大矩陣走 MPS FP16：每次呼叫先把整個 Q8 權重解碼成 FP16 寫進 116 MB 的 `WHH`，再讓 MPS 讀（`mps_gemm` 1358-1394）。每 2048-token chunk 約多 13 GB 流量，約佔 chunk 時間 2～4%（推論）。可改為 Metal 4 tensor-op kernel 直接讀量化權重（專家已經這樣做：`nc_expert_gemm_mpp_*`），屬中成本、無損。
- Prefill 每 chunk 同步一次，再為 DMTP catch-up 同步一次（`nc_engine.mm:4247-4285`）；chunk 約 1 秒，影響小。
- 影像列 prefill（`run_image_rows` 3478）走一般路徑，T≤TMAX，無特殊問題。
