# Nano Metal 四槽合批吞吐審查 R7（原始碼研究，未上機）

日期 2026-12-24（台北）。審查對象 `research/nano-r6-q8-dmtp-visionB-verified-20261224 @ d183c6d314b8bfee7422dd7296234525705a5f30`。
沿用前次研究 `research/nano-metal-perf-r0-20261224 @ 95160cd6`（R0、R2～R5）。

**性質**：只做原始碼審查、以倉庫內既有實測為校準的時間模型、CPU 原型。沒有在 Mac 上執行任何東西，沒有動 main、現役 8080、
Monitor、Reclaim、Director。所有「預估／模型」都不是實測；「實測」只引用下列已歸檔證據（皆在本倉庫）：

| 代號 | 分支 @commit | 內容 |
|---|---|---|
| X0 | `research/nano-r3-x0-forward-isolated @ efd53ae5` | 同槽 T=1～4 真權重前向 GPU P50（200 次）與逐 kernel stage-profile |
| AB | `research/nano-r6-q8-dmtp-serving-verified-20261224 @ 90385e09` | 四槽 DMTP5 cohort off/on：122.998 → 129.249 tok/s、head dispatch 613 → 335 |
| TR | 同上 `evidence/native-20261224/*/native.trace` | 每個 cohort 事件的 head GPU 時間與成員數、correctness 臂的逐 CB GPU 時間 |
| D0 | `research/nano-r5-x0-dispatch-20261224 @ b34d7ee3` | 小 dispatch／CB 等待的固定成本（tiny workload，不是模型 δ） |

## 一句話結論

四槽今天只共用 **LM head 一次讀取**；主幹 Q8 GEMV、共享專家、路由專家、MTP 草稿全部仍是四份。LM head 只占每槽每回合 GPU 時間的 **11.2%**，
cohort 又只把 head 讀取減少 45.4%（實際幾乎都是兩槽成對，從未四槽同批），所以 Amdahl 給出 1/(1−0.112×0.454)=**1.054**，實測 1.051；
就算四槽每回合都同批、head 只讀一次，上限也只有 **+9.2%**。要到 200～250 tok/s，必須讓**整個 verify 前向跨槽合批**（四槽 8 列共讀一次主幹、
head 與共享專家），模型估計 196～278 tok/s、中心值約 239 tok/s；這是模型，不是實測。

## 七個問題的答案（細節見各檔）

1. **共享與重複**（`01_SHARED_VS_DUPLICATED`）：權重只有一份唯讀映射，但每槽各自 dispatch、各自讀。跨槽共用的只有 cohort 的 head GEMV
   （`nc_engine.mm:4782-4844`）。主幹 117 個 GEMV、56 個 MoE fused、32 個 GDP、8 層 DSA、MTP 草稿區段，每回合 × 4 槽重複。
2. **時間帳本與 Amdahl**（`02_TIME_LEDGER_AMDAHL`）：每槽 T=2 verify 前向 13.47 ms 拆成 head 1.64（12.2%）、主幹 GEMV 5.47（40.6%）、
   共享專家 1.65（12.3%）、路由專家 2.48（18.4%）、router/combine 0.98、GDP 0.30、DSA 0.18、norm 0.77，另草稿約 1.1 ms。
   dispatch 數不是時間：head 是每回合約 425 個 dispatch 之一，卻占 11% 時間；613→335 的 45% 只作用在這 11% 上。
   893→334 次 CB 等待（`小豆的單一事件 CB 候選`）的上限約 0.9%，因為那些等待多半被其他槽的 GPU 工作蓋住。
3. **優先路徑**（`03_OPTIONS_RANKED`）：①跨槽 verify 前向合批（主幹＋head＋共享專家只讀一次、路由專家跨槽去重）；
   ②草稿（MTP）跨槽合批＋CPU 編碼與 GPU 重疊；③長上下文 indexer 每槽一次讀取；其餘（head NT8、相位對齊、深度調整）都在 +0～6%。
4. **對照官方實作**（`04_UPSTREAM_COMPARISON`）：本倉庫上游 HIP 已有 T=2～8 verify 專家分組且滿 4 自動分裂
   （`ncx/ncx_hip_experts_dedup.cuh:71-101`），Metal 應直接移植；llama.cpp Metal 對 2～8 列用 `mul_mv_ext`、伺服器把每槽
   sampled＋草稿 token 放進同一個 batch 一次 decode、並以多執行緒平行編碼 command buffer。方案全部沿用這些既有作法，不另造推理引擎。
5. **正確性**（`05_CORRECTNESS`）：每槽 KV、indexer、GDP conv/rec 與歷史、MTP ring、位置都留在原槽 buffer；有狀態 kernel 以「每槽一段」
   dispatch，逐段結果與今天的單槽 T=k+1 路徑相同。發現 **R7-F1：`SMGRP` 只有 64 項（`nc_engine.mm:2093`），T≥7 時可能有 80 個專家組，
   會越界寫入**；**R7-F2：`nc_route2_dedup` 的 `s_idx[40]` 與 `if (c < 4u)` 在 T≥5 會溢位或靜默丟專家輸出**（R3-F2 的具體位置）。
6. **效益排序與停止條件**（`03_OPTIONS_RANKED`）：見下表。
7. **前兩名設計與測試**（`06_TOP2_DESIGN`、`07_R8_R10_PLAN`）：原始碼位置、最小修改、張量形狀與生命週期、單/雙/四槽 A/B、數值、長上下文、
   Vision 併發。

## 方案排序（模型值；以 AB 基準 decode-only 134 tok/s 為今天）

| 序 | 方案 | 理論上限 | 預期（模型） | 記憶體 | 難度 | 主要風險 | 停止條件（實測） |
|---|---|---|---|---|---|---|---|
| 1 | **R8 跨槽 verify 前向合批**（XSV） | 頻寬下限 18～19 ms/回合 → 328～353 tok/s | 196～278，中心 239 | +約 32 MiB 列暫存，無權重副本 | 高 | 批次不變性、MoE T≤8 正確性、排程公平 | S8-0：補丁後 T=8 前向 >30 ms，或四槽 A/B <165 tok/s |
| 2 | **R9 草稿跨槽合批＋編碼重疊** | 回合再省 1～2 ms | R8 上再 +5～8%（中心 257） | +數 MiB | 中 | 草稿接受率不變的驗證 | 草稿段合批後 GPU 時間未降 ≥0.8 ms/回合 |
| 3 | R10 長上下文 indexer 每槽一讀 | 4×256K 由 181 → 206（模型） | +10～14%（僅長上下文） | 0 | 中 | indexer 選集逐位元相同 | 256K 選集任何差異 |
| 4 | head-only 路線補強（cohort 相位對齊＋`nc_gemv_q8_0_8`） | 1.092×（今天 1.054×） | 再 +3.6%；只做對齊不做 NT8 只 +0.6% | 0 | 低 | 鎖步拉長單槽延遲 | 不建議單獨做；NT8 head 是 R8 的零件 |
| 5 | MoE T≤8 分組修正（R7-F1/F2） | 無單獨效益 | R8 的必要零件 | +384 B | 低 | 見 R7-F1/F2 | 原型或 Metal 單元測試有任何丟列 |
| 6 | 單一事件 CB（小豆既有候選） | 約 +0.9% | ≤1% | 0 | 已完成 | — | 不重做；併入 R9 的事件串接 |
| 7 | 合批下 DMTP 深度 2/3 | k1 頻寬下限 353、k2 334、k3 297 | 0～+3%，可能變慢 | 0 | 中 | mixed depth 正確性 | 合批後 k2 實測不勝 k1 即固定 k1 |

**目標 200～250 tok/s 只在 R8（中心 239）或 R8＋R9（中心 257）的模型中出現，尚未實測。**

## 文件

| 檔案 | 內容 |
|---|---|
| `01_SHARED_VS_DUPLICATED.zh-TW.md` | 逐層、逐 kernel 共享／重複清單（Q1） |
| `02_TIME_LEDGER_AMDAHL.zh-TW.md` | 真實時間帳本、Amdahl、為何只有 5%（Q2） |
| `03_OPTIONS_RANKED.zh-TW.md` | 各路徑理論上限、預期、代價、風險、停止條件（Q3、Q6） |
| `04_UPSTREAM_COMPARISON.zh-TW.md` | 上游 CUDA/HIP、llama.cpp Metal、可沿用作法（Q4） |
| `05_CORRECTNESS.zh-TW.md` | 不同上下文、路由、接受率、取消、閒置槽的正確性（Q5），R7-F1/F2 |
| `06_TOP2_DESIGN.zh-TW.md` | 前兩名的原始碼位置、最小修改、張量形狀與生命週期（Q7） |
| `07_R8_R10_PLAN.zh-TW.md` | R8～R10 工作計畫、小豆實機 A/B 矩陣、門檻 |
| `tools/xslot_ledger.py` | 以 X0/AB/TR 實測校準的帳本與投影；輸出 `evidence/xslot_ledger_output.txt` |
| `tools/parse_trace.py` | 解析 TR native.trace；輸出 `evidence/trace_summary_output.txt` |
| `proto/nc_xsv_group.hpp`、`proto/test_nc_xsv_group.cpp` | 8 列專家分組（移植上游 HIP 分裂規則）與鎖步規劃器原型；輸出 `evidence/proto_xsv_output.txt` |

## 重現（CPU，不需 Mac）

```sh
cd docs/research/nano-r7-xslot-throughput
python3 -I tools/xslot_ledger.py --check
g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/xsv proto/test_nc_xsv_group.cpp && /tmp/xsv
# 需先取得 AB 分支的 native.trace：
git show origin/research/nano-r6-q8-dmtp-serving-verified-20261224:docs/nano-r3/q8-serving-dmtp/evidence/native-20261224/correctness-on/native.trace > /tmp/c-on.trace
python3 -I tools/parse_trace.py /tmp/c-on.trace
```

## 硬性限制遵守

不關閉 DMTP5、不降低權重或 KV 精度、不新增完整權重副本、不縮短 256K、不改現役 8080；Monitor、Reclaim、Director 不動。
所有新路徑都以預設關閉的旗標提出，正式合併與部署需另行授權。
