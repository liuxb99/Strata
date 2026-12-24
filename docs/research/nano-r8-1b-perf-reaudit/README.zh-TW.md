# Nano Metal R8.1b 效能重審（原始碼研究，未上機）

日期 2026-12-24（台北）。基準：`research/nano-r8-0-forward-measured-20261224 @ 50d7c0f`（內含 R7 審查 d3200705 與 R8-0 實測），
CPU 狀態契約 `@ 0498b306`（另一分支，本輪只引用）。R8-1 候選源碼未推送，本輪看不到，其量測以使用者回報為準
（`evidence/USER-REPORTED-R8-1.txt`）。

**性質**：原始碼審查＋以實測校準的帳本＋CPU 示意。沒有在 Mac 上執行任何東西；沒有動 main、正式 8080、Monitor、Reclaim、Director；
沒有改引擎原始碼。不進入 R8-2 跨槽接線。

## 一句話結論

T8＝30.88 ms 中，頻寬型下限只有 **19.7 ms**（GEMV 類 4.44 GB＋路由專家 5.13 GB＋小 kernel 2.7 ms）；多出的 **11.2 ms** 由三件事組成：
**8 列 GEMV 撞到指令／L1 牆（約 5.4 ms，舊 NT8 實測只剩 3.6 TFLOPS／239 GB/s）**、**NT8 寬度懲罰（約 2.6 ms，與 `nc_row_dot2_t` 的 non-full 通用分支一致）**、
**約 3.2 ms 未拆部分（最可能是共享專家的 NT8 暫存器拖慢路由 kernel）**。最大槓桿是「**列阻塞 Q8 GEMV**」（每個 simdgroup 4 列，一次 activation 載入供 4 列用，
每列算式完全不變），其次是「**共享專家移出路由 kernel**」。模型估 T8 可到 **20.9～25.2 ms**、中心約 23 ms；這是模型不是實測。

另一個新發現 **R81-F1**：`nc_multi_gemv6_gguf` 在 kernel 內對 codec 做 switch，T1 只有 **418 GB/s**（同為 Q8 的專用 `nc_gemv_q8_0` 是 608 GB/s）；
改成 Q8 專用分支，**任何 T（含今天正式的單槽解碼）每個 forward 約省 1.5 ms**（待 E1 實測）。

## 六個問題的答案

1. **時間與頻寬帳本**（`01_LEDGER_T8`）：見上；主幹（multi_gemv6 2.18 GB）、gemv_q8（含 head 0.86 GB，共 1.44 GB）、共享專家 0.75 GB、路由專家 0.686 GB/列，
   各家族實測有效頻寬與 8 列算力牆都列出；dispatch 固定成本（D0 斜率）只有 0.5～1.3 ms。
2. **方案比較**（`02_OPTIONS`）：列阻塞 GEMV（K1）最大；共享專家移出（K2）次之；間接 dispatch（實際 U）在均勻路由下 <0.2 ms；
   專家重複讀取只在 ≥5 列選同一專家時發生，等 E3 實測；fp32 simdgroup matrix 可能更快但改變舊 T1 數值；M5 Neural Accelerator 需要 fp16/bf16 activation＝降精度，不採用。
3. **數值**（`03_NUMERICS_T1_CANONICAL`）：找到五處算式差異（路由 stage1 fma 形式、**stage2 8 項串列 vs dot+dot**、**non-full 通用分支**、**注意力 split 32 vs 16**、稠密 w1 通用 kernel）。
   改成「每列沿用舊 T1 算式、權重仍只解碼一次」→ T1 不變、批次不變性、每列等於逐 token T1（誤差 0），且 DMTP 貪婪輸出等於不開 DMTP。
4. **追蹤與 A/B**（`04_TRACE_AB_PLAN`）：階段 0 先跑 6 個幾乎不改程式的量測（E1 單張量 GEMV 掃 M、E2 候選 stage-profile、E3 實際 U/spill、E4 暫存器與佔用率、
   E5 第一分歧二分、E6 逐列 parity），再依決策表做 K0→K1→K2；每階段有數值與時間停止條件。
5. **替代架構**（`05_ALTERNATIVES`）：A 案「兩槽成對（T4，用已驗收 kernel）」模型 163～187 tok/s、低風險，是保底；主線 C 案模型 204～243（加草稿合批 228～278）。
6. **限制**：單份唯讀權重、四槽 256K、Q4 KV、DMTP5、Vision、Monitor、Reclaim、原精度（FP32 activation/累加）全部保留；不採用任何降精度路徑。

## 建議順序（先最大收益）

| 階段 | 內容 | 預期 T8（模型） | 停止條件（實測） |
|---|---|---|---|
| 0 | E1～E6 裁決量測 | — | E2 顯示無一項 >門檻 → 停止回報 |
| 1 | K0 寬度正確化＋T1-canonical | 28.8 | T1 SHA ≠ 官方、或逐列有任何位元差 |
| 2 | K1 列阻塞 Q8 GEMV＋multi_gemv6 去 switch | 23.4～26.1 | RL4 在 M=8 未比 RL2 快 ≥25% |
| 3 | K2 共享專家移出＋並行去重 | 20.9～25.2 | 路由段 >1.25 ms/列 或分組不符 |
| 決策 | T8 ≤23 → R8-2；23～27 → R8-2 但目標 ≥190；>27 → A 案 | | |

## 使用者決策（2026-12-24 23:32 台北，全部同意）

- **U-81B-1 已同意**：verify T2～8 每列改用舊 T1 算式；允許 T2～4 末位改變，但須證明更符合 T1 語義（06 §2）。
- **U-81B-2 已同意**：新停止線 ≤23 ms 進 R8-2（目標 ≥250 tok/s）、23～27 ms 繼續四路（≥190）、>27 ms 兩槽成對為保底、保留 T8 研究；只以正確性通過後的實測裁決。
- **U-81B-3 已同意**：R8-1 候選推到隔離研究分支，不合 main、不部署。

**完整實作計畫：`06_IMPLEMENTATION_PLAN.zh-TW.md`**（交小豆依序實測；Claude 持續審查與建模）。

## 文件

| 檔案 | 內容 |
|---|---|
| `01_LEDGER_T8.zh-TW.md` | 實測帳本、各家族頻寬、T8 拆解、R81-F1 |
| `02_OPTIONS.zh-TW.md` | 各方案效益/難度/風險、投影、吞吐對照 |
| `03_NUMERICS_T1_CANONICAL.zh-TW.md` | 算式差異 A1～A6 與不增加讀取的修正 N1～N5 |
| `04_TRACE_AB_PLAN.zh-TW.md` | 階段 0 量測、K0～K2、停止條件 |
| `05_ALTERNATIVES.zh-TW.md` | A～E 架構比較 |
| `06_IMPLEMENTATION_PLAN.zh-TW.md` | 已批准的完整實作計畫：正確性閘門 C0～C7、階段 0、K0／R81-F1／K1／K2、效能矩陣 M0～M8、停止線 |
| `tools/r81b_ledger.py` | 讀 R8-0 profile log（本分支內）＋使用者回報時間；輸出 `evidence/r81b_ledger_output.txt` |
| `proto/test_canonical_rows.cpp` | CPU 示意：列阻塞位元不變、其餘三種算式差異會動位元；輸出 `evidence/proto_canonical_output.txt` |
| `proto/nc_gemv_q8_rb.metal.txt` | K1 kernel 草稿（**未編譯**） |
| `evidence/USER-REPORTED-R8-1.txt` | 使用者回報的 R8-1 實測（未歸檔於倉庫） |

## 重現（CPU）

```sh
cd docs/research/nano-r8-1b-perf-reaudit
python3 -I tools/r81b_ledger.py --check
g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -o /tmp/canon proto/test_canonical_rows.cpp && /tmp/canon
```
