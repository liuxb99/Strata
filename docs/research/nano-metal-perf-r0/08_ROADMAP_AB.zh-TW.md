# 08 R1～R6 路線與實機 A/B 驗收（交小豆）

共同規則：A＝現役 96634f1（`NC_MAP_RO=1`、Q4 KV、4×256K、DMTP5 k1、Vision、Monitor、Reclaim），B＝同一 binary 加候選開關（預設關）。同 metallib、同模型檔 SHA、同 prompt 組、greedy 時逐 token 比對。不同時載兩個模型；H3 與 Director 准入規則照舊。每項分開提交，一項一個開關，便於回滾。

## R1：先量測，再做四個「小改大效益」的無損修正

**R1-0 量測（不改程式行為）**
1. GGUF header-only 型別統計（只讀 header，不載入）：確認主幹 Q8_0、router F32、專家 IQ3 分布 → 校正 `tools/nano_perf_ledger.py`。
2. 裝置峰值頻寬：用既有 `bench_matrix`／簡單 copy kernel 量 GB/s；算 plain decode 的頻寬利用率。
3. `NC_PROF=1` 單請求 64 token：每個 kernel 的 ms/token，換算各 GEMV 的實際 GB/s；`bench_dispatch` 量相依 dispatch 間隔。
4. decode tok/s 對上下文長度：4K／32K／128K／256K 填滿後的 plain 與 DMTP（驗證 D1）。
5. 取樣請求（temperature 0.7、top_p 0.9）的 tok/s 與 `sample_token` CPU 時間（驗證 S2）。
6. DMTP：每回合 commit／GPUStart／GPUEnd／返回時刻（S1 的空轉）；目標 token 是否在 proxy 詞表內，依繁中／英文／程式碼分開（S3）。
7. Vision：固定圖片組在「孤立」與「三槽同時解碼」兩種條件的編碼秒數與同步 CB 數（驗證 V1/V5 的擬合）。
8. 同一請求只送 slot 0 vs 只送 slot 3（M2）。

**R1 修正（全部無精度變化）**
| 項目 | 開關（建議名） | 通過條件 |
|---|---|---|
| V2 租約提前釋放 | `NC_VISION_EARLY_RELEASE=1` | 長 prompt＋圖期間，另一槽圖片請求不再 busy；結果相同 |
| V1 GPU softmax＋單 CB 注意力 | `NC_VISION_GPU_ATTN=1` | 1024² 編碼 ≤10 s；嵌入 cos ≥0.99999；同 prompt greedy 輸出相同 |
| S1 回合拆 CB＋忙等 | `NC_SPEC_SPLIT_CB=1` | 8 題 token 逐位元相同；ms/round 下降；單路平均 tok/s 上升 |
| M2 子槽 residency set | `NC_SLOT_RESSET=1` | slot 0／3 速度差縮小；四槽 READY 與記憶體帳本不變 |

## R2：Vision GPU 常駐、keep-alive、草稿詞表

| 項目 | 通過條件 |
|---|---|
| V3 mmproj 唯讀映射＋GPU BF16 展開＋單 CB linear | 映射 dirty=0；每張圖同步 ≤100 次；448² ≤2 s |
| V4 elementwise 上 GPU，activations 租用 prefill 工作區 | 編碼期間 host 匿名峰值 <100 MB；1540² 編碼時間有界 |
| M3 GPU keep-alive（短視窗、壓力即停） | 間隔 2～4 s 的追問 TTFT 下降；壓力 >1 時確實暫停；H3 准入數字不變差 |
| S3 proxy 詞表擴充（若 R1-0 顯示詞表外比例高） | 輸出不變；繁中 α 上升 |

## R3：取樣路徑

| 項目 | 通過條件 |
|---|---|
| S2-a GPU top-2048 候選＋取樣 pipeline | 同 seed 逐 token 與 A 相同；取樣 tok/s 上升 |
| S2-b 無損取樣投機（Target Direct Sample Match） | 同 seed 逐 token 與 plain 取樣相同；tok/s 上升 |

## R4：長上下文與 prefill（無損部分）

| 項目 | 通過條件 |
|---|---|
| D1/P1 多 TG top-k、直方圖併入 scores、verify 共用 ikc | 合成測試 SEL 全等；256K decode tok/s 上升；256K TTFT 下降 |
| S5 GDP 歷史精簡 | token 逐位元相同；每槽記憶體 −最多 241.5 MiB |
| P2 TMAX（配合記憶體 R0 P1 共用工作區） | 32K/128K TTFT 下降；四槽總配置不增加 |
| K1/K2（只有 R1-0 量到值得才做） | token 相同；ms/token 下降 |

## R5：架構級（需使用者同意）

| 項目 | 閘門 |
|---|---|
| M1 跨槽 row batch decode | **U-PR-1**：改變 `device_row_batch=0` 合約；先證明列不變性 |
| S6 LOOK／PRED 草稿來源 | 無損，但新增請求欄位（PRED）需確認 API 行為 |
| K4 預錄 decode 圖（ICB／Metal 4） | 只有 S1 後 CPU 編碼仍 >5% 才做 |

## R6：會改變數值的選項（只在使用者明確同意後）

| 項目 | 閘門 |
|---|---|
| V6 Vision FP16/BF16 matrix 單元與融合注意力 | **U-PR-2**：嵌入誤差門檻與圖片理解題組 |
| indexer K 改 INT8/FP8、prefill 打分改 matrix 單元 | **U-PR-3**：SEL 重疊率 ≥99.9%、needle 與長文品質不退 |

## 使用者閘門一覽

- **U-PR-1**：是否允許做跨槽合批（改變現行多槽合約，成本高，四路吞吐可能 2.5 倍以上）。
- **U-PR-2**：Vision 是否允許改用 FP16/BF16 矩陣單元（再快 2～4 倍，但數值會變）。
- **U-PR-3**：長上下文 indexer 是否允許量化或改矩陣打分。
- R1～R4 全部無精度變化，不需新閘門；照既有規則逐項實機驗收。
