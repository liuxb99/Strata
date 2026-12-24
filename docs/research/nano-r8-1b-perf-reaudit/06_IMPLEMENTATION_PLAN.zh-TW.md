# 06 R8.1b 完整實作計畫（依使用者 2026-12-24 23:32 批准）

分工：**小豆**依本檔順序在隔離實例實作、實測、自主滾動開發；**Claude** 持續源碼審查、效能建模，並在每個階段結果回來後提出下一輪最有效方案。
現役 8080 與 main 不動；正式部署另行授權。

## 0. 已批准決策（使用者原話摘要，2026-12-24 23:32 台北）

| 編號 | 決策 | 本計畫的落實 |
|---|---|---|
| D1 | 允許 verify T2～8 每列改用舊 T1 算式；允許現行 T2～4 末位改變，但**必須證明新算式更符合原始 T1 數值語義** | §2 正確性閘門 C0～C7；「更符合」的定義與證明方式見 §2.1 |
| D2 | 新停止線：T8 ≤23 ms 進 R8-2 並追求四路 ≥250 tok/s；23～27 ms 繼續四路合批、階段目標 ≥190；>27 ms 以兩槽成對 T4 為保底候選，**保留 T8 研究**。**只以正確性通過後的實測裁決，不以模型裁決** | §6 |
| D3 | R8-1 候選推送到隔離研究分支，保留完整 commit、基準、原始數據與可重現測試；不合 main、不部署 | §1 |
| D4 | 依階段 0（E1、E2、E3）→ K0 → R81-F1 → K1 → K2 → 組合效應；每項獨立 A/B＋累積矩陣 | §3～§5 |
| D5 | 四路 256K、Q4 KV、單份權重、DMTP5、Vision、Monitor、Reclaim 全保留；禁止降精度、縮上下文、複製模型 | 每階段 §7 共同檢查 |

## 1. 分支與基準

| 項 | 名稱 | 說明 |
|---|---|---|
| 研究文件 | `research/nano-r8-1b-perf-reaudit-20261224` | 本檔所在；Claude 維護 |
| R8-1 候選 | 建議 `research/nano-r8-1-nt8-candidate-20261224`，parent = `50d7c0f` | 原樣推送：完整 commit、build 指令、metallib/執行檔 SHA、T1～8 的 4,800 個 GPU 回執原始檔、parity 收據 |
| 實作分支 | 建議 `research/nano-r8-1c-kernels-20261224`，parent = 候選分支 | 每個 K 一個 commit、一個預設關閉的旗標，舊路徑保留作控制組 |
| 旗標 | `NC_R8_K0`、`NC_R8_Q8MULTI`、`NC_R8_RB=2/4/8`、`NC_R8_SHSPLIT` | 互不依賴，可任意組合；全部未設＝今天的行為 |

## 2. 正確性閘門（每個 K 進入效能矩陣之前都要過）

### 2.1 「T1 語義」的定義與「更符合」的證明

- **定義**：參考值 = 同一輸入、相同 KV／位置／GDP／MTP 狀態下，**逐 token 依序跑 T1** 的結果（X0 已有此基準：`sequential_ref`）。
- **今天**：T2～4 verify 對此參考有 452,888／688,158／940,176 位元差（X0 實測），max abs 5.245e-6；T6～8 第六列 7.629e-6（R8-1 實測）。
- **新算式的要求**：對此參考 **0 位元差**。這直接證明「更符合原始 T1 語義」：舊 T2～4 是另一組算式的結果，新算式與 T1 完全相同。
- 不放寬門檻；若有剩餘差異，必須用 §2.3 定位到 kernel 與算式並寫明原因。

### 2.2 閘門項目

| 編號 | 比對 | 方法 | 通過條件 |
|---|---|---|---|
| C0 | T1 對官方 metallib 舊 T1 | X0 `T=1` logits SHA；同 prompt 前 512 token greedy | SHA 相同、token 相同 |
| C1 | 每層 activation | `--trace`（`trace_flush` 每個 block dump 殘差流 `T×3×3072` float）；批次 T=2..8 的第 r 列 vs 逐 token T1 的第 r 個 token | 40 個 block 全部逐位元相同 |
| C2 | logits | X0 擴充逐列 `bit_diffs/max_abs/argmax`（E6） | 每列 bit_diffs=0 |
| C3 | 批次不變性 | 同一列放在寬度 1..8、不同列位置、不同同批成員順序 | 所有組合 SHA 相同 |
| C4 | KV／indexer／GDP 狀態更新 | 批次後 `kc/vc/ikc` 寫入列、`CONVALL/RECALL`、`RHIST/CHIST` 的 SHA vs 逐 token T1 後的 SHA | 全部相同 |
| C5 | greedy token 與 draft acceptance | DMTP5 開 vs 關（同 prompt、temperature 0、seed 43）；各回合 drafted／verified／accepted 序列與 hash | 輸出 token 完全相同；開 DMTP 的每回合 verify 結果 = 關 DMTP 的對應 token |
| C6 | 長上下文 | 起始位置 ≈2,040（跨過 2048 indexer 門檻）、32K、128K、≈250K 各跑 T=1..8；indexer `SCORES/SEL` 逐列 SHA | 同 C1～C4；選集與順序相同 |
| C7 | 重複性 | 同 T 首尾兩次 | 位元相同（X0 既有） |

### 2.3 剩餘差異定位（若 C1～C6 任一失敗）

1. C1 找第一個不同的 block；2. 在該 block 用 `NC_SKIP*`／單 kernel dump 找第一個不同的 kernel；
3. 對照 03 的 A1～A6 與下列已知候選：路由 stage1 fma 形式（A1）、stage2 8 項串列（A2）、non-full 分支（A3）、注意力 `nsplit`（A4，`nc_dsa_q4_msl.hpp:127-131` 的分段依每列自己的 `n=pos0+t+1`，改成 32 後應與 T1 相同）、
稠密 w1（A5）、router（A6）、GDP step 的批內遞迴（`nc_kernels.metal:2475-2520`：批內 conv 窗 `p0..p2` 與遞迴狀態 `s_a/s_b` 留在暫存器，T1 則每步寫回再讀 `cstate/rstate`；float 存取是精確的，同一份程式碼，預期位元相同，C1 確認）、
indexer 分數（`:1364-1396` 每列獨立，預期相同）；4. 寫入報告：哪個 kernel、哪個算式、為何不同、修法或為何不可修。

## 3. 階段 0（不改 kernel，先做）

| 編號 | 內容 | 產出 | 裁決 |
|---|---|---|---|
| E1 | `--bench <tensor> --bench-m M`，M=1..8；張量：GDP in-proj 一片、`output.weight`、一個共享專家 w1、一個稠密 w1 | 每張量 ms、TFLOPS、GB/s（`gemm32/64` 欄只作參考，half activation 不能採用） | 8 列 GEMV 牆的實際大小；Q8 專用 vs 通用的差距 |
| E2 | R8-1 候選臂 stage-profile，T=1、4、8 各 1 次 | 逐 kernel 時間 | 拆開 T8 未知的 3.2 ms；決定 K1 與 K2 誰先 |
| E3 | 每層 `SMMETA[0]`（U）與滿 4 組數（spill）用真實文字連續 8 token、及四槽各 2 列兩種情境 | 28 層 U/spill 直方圖 | 重複讀取與間接 dispatch 值不值得做 |
| E4（輔助） | Xcode GPU 擷取：暫存器數、occupancy、記憶體讀取計數 | 每 kernel 一列 | H5（暫存器拖慢路由 kernel）是否成立 |
| E5/E6（輔助） | §2 的追蹤與逐列 parity 工具 | 工具本身 | 之後每階段共用 |

## 4. 逐項實作（順序依使用者指定；E2 若顯示 K2 收益大於 K1，Claude 會建議對調）

| 步 | 內容（原始碼位置見 02、03） | 單項 A/B | 單項停止條件 |
|---|---|---|---|
| K0 | NT=1..8 寬度正確化：Q8／fast codec 範本全實例化、host 依 M 選；路由分組每成員用 T1 算式（`nc_acc4_fma`、`nc_acc2_chain8` 共用 inline）；注意力 `nsplit=32`；稠密 w1 用 `nc_gemv_q8_0_<M>` | 候選 NT8 vs K0 | C0～C7 任一失敗；T1～4 比舊路徑慢 >0.2 ms |
| R81-F1 | `nc_multi_gemv6` 拆出 Q8 專用、無 codec switch 的 kernel（算式＝`nc_row_dot2_t` Q8 full 分支） | K0 vs K0+F1；**單路**（T1 服務解碼 tok/s）與**多路**（今天四槽 4×256）各一組 | 單路 T1 前向快 <0.5 ms 即判為無效（保留但不計入路線） |
| K1 | 四列阻塞 GEMV（`proto/nc_gemv_q8_rb.metal.txt`）：RL=2（控制，應與 K0 位元相同）、RL=4、RL=8；套到 `nc_gemv_q8_0`、Q8 multi、共享專家 | 同張量 RL2/4/8 × M=1..8（E1 工具）；X0 T1..8 | RL4 在 M=8 未比 RL2 快 ≥25%；或 M=1 慢 >3%（則只在 M≥5 用） |
| K2 | 共享專家移出 `nc_moe_fused_dedup_c`、用 K1 kernel 兩次 dispatch；路由 kernel 只留 CNT≤4；route2_dedup 並行去重（輸出順序＝HIP 分裂規則） | K1 vs K1+K2；量多一次 dispatch 的成本與 spill 改善 | 路由段每列 >1.25 ms 且 E4 顯示佔用率未改善；分組與 CPU 參考不同 |
| 組合 | 2^4 中有意義的組合（見 §5），**不假設可相加** | 累積矩陣 | — |

每項的研究重點（使用者指定）：K1 要量 activation 重用、暫存器壓力、L1 效率；K2 要量額外 dispatch 成本與 spill 改善；R81-F1 要分別驗證單路與多路。

## 5. 效能矩陣（每一格都要記錄）

欄位：T1～T8 GPU P50/P95（200 次）、逐 kernel GPU 時間（profile 1 次）、各家族有效頻寬（邏輯位元組／時間，標 [推估]）、
暫存器數、spill（暫存器溢出到記憶體）、occupancy、`currentAllocatedSize` 峰值、端到端吞吐（單路 T1 服務、四槽 4×256 與 4×1024、各 3 組）、Swapout、strict free。

| 列 | 組合 | 用途 |
|---|---|---|
| M0 | 舊路徑 | 基準 |
| M1 | R8-1 候選 NT8 | 已有 4,800 回執，補 profile |
| M2 | K0 | 單項 |
| M3 | K0＋R81-F1 | 單項 |
| M4 | K0＋K1(RL4) | 單項 |
| M5 | K0＋K2 | 單項 |
| M6 | K0＋R81-F1＋K1 | 累積 |
| M7 | K0＋R81-F1＋K1＋K2 | 累積（主線） |
| M8 | M7 換 RL8 | K1 變體 |

交互作用檢查：若 M7 的節省 < M3、M4、M5 各自節省之和的 70%，記錄為「重疊」並由 Claude 重新建模（例如 K1 已解除佔用率問題，K2 收益變小）。

## 6. 停止線裁決（只用 §2 通過後的實測）

| M7 實測 T8 | 下一步 |
|---|---|
| ≤23 ms | 進 R8-2 跨槽接線（R7 設計＋0498b306 狀態契約），目標四路 ≥250 tok/s（需 R9 草稿合批） |
| 23～27 ms | 繼續四路合批，階段目標 ≥190 tok/s；Claude 依 E2/E4 提出下一輪 kernel 方案 |
| >27 ms | 兩槽成對 T4 列為保底候選（用已驗收 kernel，模型 163～187 tok/s）；T8 研究保留，不放棄四路真正合批 |

## 7. 每階段共同檢查（D5）

四路 256K admission 不變、Q4 KV、`NC_MAP_RO=1` 單份權重、DMTP5 開、CPU Vision 七圖 fixture 首 logits 不變、Monitor/Reclaim/Director 不受影響、
FP32 activation 與累加、無模型或權重副本；正式 8080 只在獨占維護窗暫停並精確恢復（沿用 R8-0 收據格式）。

## 8. 回報格式（小豆 → Claude）

每階段推一個 commit：`evidence/<stage>/` 內含原始 stdout/stderr（分開寫）、parser、SHA256SUMS、§2 閘門結果表、§5 矩陣該列、
實測與推估分欄。Claude 收到後更新 `tools/r81b_ledger.py` 的輸入、重建模型、提出下一輪排序。
