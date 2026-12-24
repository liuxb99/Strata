# 06 前兩名的最小修改設計（Q7）

行號皆為 `d183c6d`。所有新路徑預設關閉，以旗標 `--serve-xslot-verify`（環境變數 `NC_XSV=1`）開啟，與 `--serve-q8-head-cohort` 互斥
（XSV 已包含 head 合批）。不改權重、量化、KV 格式、256K、DMTP5 k 值。

---

## 第一名　R8：跨槽 verify 前向合批（XSV）

### 1. 資料流（每回合）

```
各槽執行緒（4 條，並行）                     協調者（1 條）                          GPU
IDS[0]=cur
run_draft_only(Tc,Lm,pos,k)  ── 自己的 queue ───────────────────────────────▶ 草稿 CB（各槽，並行）
  waitUntilCompleted（R8a；R9 改事件）
xsv->submit({lease,pos,k+1}) ─▶ 收齊所有 eligible 槽或等到 W（預設 1 ms）
   （阻塞）                       plan_round：整窗、≤8 列、輪轉起點
                                  memcpy 各槽 IDS[0..k] → B.IDS[row0..]
                                  B.encode_forward_xslot(XBatch) ── B.q ────▶ 一個 verify CB（8 列）
                                  commit、wait、分類 fence
◀───────── 結果已寫入各槽 OUTTOK／HROWS／RHIST／CHIST／KV
既有接受邏輯（nc_engine.mm:4631-4690）照舊：m、E[]、emit、MBUF、Tc/Lm/ppos
```

只有一個槽 eligible 時不經協調者，直接走今天的 `run_spec_round`（`3378-3399`）。

### 2. 原始碼修改點

**Metal kernel（`nc_kernels.metal`）**

| # | 位置 | 修改 | 原因 |
|---|---|---|---|
| K1 | `4475-4478` | 增加 `nc_gemv_q8_0<8>` 實例（`host_name("nc_gemv_q8_0_8")`），範本本身不改 | Q8 主幹與 head 8 列一次讀；`acc0[8]`、`acc1[8]` |
| K2 | `2769-2770` | `s_idx[40]`、`s_w[40]` → `[80]` | R7-F2：T≤8 |
| K3 | `2829-2852`（`nc_route2_dedup` 去重迴圈） | `if (f < 0)` 改為 `if (f < 0 \|\| groups[f].count == 4u)` 開新組並 `slot_of[e]=U`；否則加入 | 移植 HIP `k_group_verify_hip` 分裂規則（`ncx_hip_experts_dedup.cuh:71-101`）；原型 `proto/nc_xsv_group.hpp::group_spill` |
| K4 | `1765-1790`（`nc_moe_dedup_small`） | `ge/gc/gq[40]` → `[80]`＋同一分裂規則 | 保持兩支一致 |
| K5 | `1923-1940`、`5333-5350`（`nc_moe_fused_dedup`、`nc_moe_fused_dedup_c` 共享專家段） | `a0[4]/a1[4]` → `[8]`；增加 `p.T` 5..8 → `nc_row_dot2_t<..,8>`／`nc_row_dot2_n<8>` | R7-F3 |
| K6 | 路由專家段（`5371-5410`） | 不改：`grp.count≤4` 不變，grid 已按 T×10 上限配置 | 分裂規則保證 count≤4 |

**Host（`nc_engine.mm`）**

| # | 位置 | 修改 |
|---|---|---|
| H1 | `2093` | `SMGRP = nb(64 * 24)` → `nb(80 * 24)`（R7-F1，無條件） |
| H2 | `1477-1493`（`gemv` Q8 快速路徑） | 新成員 `xsv_nt8`：為真時 Q8_0 一律用 `nc_gemv_q8_0_8`（M 2..8），否則照舊 |
| H3 | `2590-2596`（稠密 FFN `fast_ded`） | 同上，`xsv_nt8` 時 Q8 用 `_8` |
| H4 | `2166-2200`（`multi_gemv_arr`） | `xsv_nt8` 時 `nt=8`（`nc_multi_gemv6_gguf_8` 已存在） |
| H5 | `2381`、`2418`（`fast_moe`） | `T>=2 && T<=4` → `T>=2 && (T<=4 \|\| xsv_nt8&&T<=8)`；fused 條件 `T<=4` 同改 |
| H6 | 新函式，放在 `encode_forward_fast`（`2563-2634`）旁 | `encode_forward_xslot(const XBatch&)`，見 §3 |
| H7 | 新函式，拆自 `fast_gdp`（`2293-2309`）與 `fast_dsa`（`2318-2361`） | `seg_gdp_state(slot, fl, seg, B)`、`seg_dsa_state(slot, fl, seg, B)`：狀態綁 `slot`、列 buffer 綁 `B` 加偏移 |
| H8 | 新函式，放在 `make_execution_slot`（`3621-3692`）旁 | `make_batch_context(8)`：共用權重、`TMAX=8`，只配 `NC_SLOT_MAIN` 與 `alloc_fast` 的列 buffer，**不配 KV/ikc/CONVALL/RECALL/SCORES** |
| H9 | 新函式，拆自 `run_spec_round` 非 adaptive 分支（`3391-3398`） | `run_draft_only(Tc,Lm,pos,k)`：同 CB 內容去掉 `verify_encode` |
| H10 | `4606-4630`（spec 迴圈） | `xsv && xsv->multiple_eligible()` 時：`run_draft_only` → `xsv->submit(...)`，`ak=k`；其餘接受碼不動 |
| H11 | `4745-4760`（admission）、`4782-4844`（cohort 建立處） | 加批次暫存位元組到 `lazy`；建立 B 與協調者；與 cohort 互斥 |
| H12 | 新標頭 `nc_xslot_verify.hpp` | 照 `nc_q8_service_cohort.hpp` 的 lease／generation／cancel／finish／fence 分類；`Intent{lease,pos0,rows}`、`plan_round`（原型 `proto/nc_xsv_group.hpp`）、等待窗 W |

### 3. `encode_forward_xslot` 每層的綁定

`R` = 本回合總列數（≤8），段 `s` = 第 s 個槽，`r0` = 段起始列，`n` = 段列數，`p0` = 段位置。

| 步驟 | 執行次數 | 讀（綁定） | 寫（綁定） |
|---|---|---|---|
| embed、`read2_off` | 1（R 列） | `B.IDS` | `B.Sa`、`B.X`、`B.XH` |
| GDP 投影 j6 | 1（R 列） | `B.X/XH` | `B.PROJ[R×18528]` |
| `nc_gdp_step` | 每段 | `B.PROJ`＋`r0·18528·4`；`s.CONVALL/RECALL`；hist 時 `s.RHIST/CHIST`；`T=n` | `B.U`＋`r0·1536·4` |
| fwht、`wo` | 1 | `B.U/UH` | `B.UPD` |
| DSA j4 | 1 | `B.X/XH` | `B.QKV`（區塊依 R 排：q `R·4096`、k `R·256`、v `R·256`、ik `R·128`） |
| `nc_q4_dsa_kv_write` | 每段 | `B.QKV` 的 k/v/ik 各加 `r0·256`/`r0·256`/`r0·128`；`p0` | `s.kc/vc/ikc[lid]` |
| indexer GEMV | 1（若任一段 `p0+n>2048`） | `B.X/QIN` | `B.QIW`（`R·512｜R·4`） |
| `nc_dsa_scores/topk` | 該段 `p0+n>2048` 才做 | `B.QIW`＋`r0·512·4`、權重 `(R·512+r0·4)·4`；`s.ikc` | `s.SCORES`、`s.SEL` |
| `attn_part/merge` | 每段，`nsplit = (n==1)?32:16`（與今天相同） | `B.QKV`＋`r0·4096·4`；`s.kc/vc/SEL` | `s.PACC/PML` → `B.ATT/ATTH`＋`r0·4096·4` |
| `wo`、MoE、`write_read` | 1（R 列） | B | B |
| head | 1（`nlog=R`，NT8） | `B.X/XH` | `B.LOGITS[R×262144]` |
| epilog | 每段 | `B.X` 的段列、`B.LOGITS` 的段列 | `s.HROWS`、`s.OUTTOK[0..n)`（診斷時再複製 `s.LOGITS`） |

段與段之間不寫同一 buffer，第二段起第一個 dispatch 設 `nobar`（`nc_engine.mm:1331`），讓四槽的 GDP/DSA 小 kernel 可重疊。

### 4. 張量形狀與記憶體（R=8）

| buffer | 形狀 | 位元組 |
|---|---|---|
| `B.X/XH/XS/UPD/UPD2/XSH` | 8×3072 f32 | 各 96 KiB |
| `B.Sa/Sb` | 8×3×3072 f32 | 各 288 KiB |
| `B.PROJ` | 8×18528 f32 | 579 KiB |
| `B.QKV` | 8×4736 f32 | 148 KiB |
| `B.HQ/AQ/AHQ` | 88×4096 f32 | 各 1.38 MiB |
| `B.AQH/AHQH` | 88×4096 f16 | 各 0.69 MiB |
| `B.HD/HDH` | 8×12288 f32 | 各 384 KiB |
| `B.IDX/WGT` | 8×10 | 320 B |
| `B.SMGRP` | 80×24 B | 1,920 B |
| `B.LOGITS` | 8×262144 f32 | 8 MiB |
| 其他（`ATT/ATTH/QIN/QIW/SEL` 等） | 8 列 | < 2 MiB |
| **合計（估）** | | **約 20 MiB**；admission 以 32 MiB 計 |

### 5. 生命週期

- B 由協調者持有到程序結束；B 的列 buffer 只在一個 verify CB 內有效，下一回合覆寫。
- `XBatch` 只放 live lease 的 `Engine*`；協調者在編碼前、完成後各檢查一次 generation。槽在 `issued/waiting` 時 `finish()` 一律失敗（照 `Q8Cohort::finish`）。
- CB 以 ARC 持有所有綁定 buffer 到完成；結果（OUTTOK/HROWS/RHIST/CHIST/KV）在槽執行緒讀完、送下一個 intent 前不會被別人寫。
- 取消：取消槽仍在已送出的 CB 中完成計算，但只寫自己的 buffer；完成後 generation 不符 → `Cancelled` → 該槽走 `cohort_abort` 的 `eng.reset()`。
- Fence：Complete → Projected；Error → 全批成員 ErrorFenced 並重置；Unknown → 毒化、不重用（與今天 cohort 的 `exit(5)` 一致）。

### 6. 數值策略

- `xsv_nt8` 讓逐列 kernel 不論 R 是 2 還是 8 都用同一組 NT8 範本 → 同一槽的結果與同批成員無關（批次不變性）。
- 路由專家組的成員數（1..4）隨同批成員而變；`nc_dot4_multi_k<code,CNT>` 各成員自有累加、K 順序相同，**推論**逐位元不變，必須以 Metal 單元測試確認（S8-2）。
- GDP/DSA 每段參數與今天相同 → 預期逐位元相同。

### 7. CPU 成本

每回合 dispatch ≈ 425＋（S−1）×（32 GDP＋8×3～5 DSA）≈ 600。R8a 的編碼（估 0.5～1 ms）露在 GPU 之外；R9 用重疊消除。

---

## 第二名　R9：草稿跨槽合批＋編碼重疊

### 1. 改法

1. `run_draft_only` 的內容（`encode_mtp_flush_ctx` `2977-2997`、`encode_restore_state` `3345-3354`、`encode_mtp` `3028-3275`、`encode_draft_head` `3276-3343`）
   拆成「逐列」與「每槽」兩類：
   - 逐列、合批：`nc_embed(IDSM)`、`nc_mtp_pair`、`mtp_linear`、`rms_rot`、wq/wk/wv、MTP MoE（route＋fused）、`up_combine_res`、`rmsnorm`。MTP 權重讀一次。
   - 每槽一段：`nc_restore_state`（31.6 MB 讀寫）、`nc_mtp_kv_ring_append_i8`、`nc_mtp_mqa_ring_part_i8`（`nsplit` 依該槽 `kv_len`）、proxy head 三步
     （`PROXY_DVOCAB/CODES/SCALES` 每槽不同）、`nc_map_token`。
2. 協調者的 queue 上一回合送兩個 CB：A＝批次草稿、B＝批次 verify。同一 queue 依序執行，所以 B 不需事件；CPU 在 A 執行時編碼 B（照 llama.cpp `ggml-metal-context.m:488-518` 的先提交後續編）。
   每回合只等一次（B 完成）。小豆的單一事件 CB 候選用在「槽自己的 queue → 協調者 queue」需要跨 queue 時（例如 plain 槽仍在自己的 queue 取樣）。
3. 草稿 token 由 A 直接寫進各槽 `IDS[1..k]`；B 的開頭用 GPU 複製 kernel 把各槽 `IDS[0..k]` 收進 `B.IDS`（取代 R8a 的 CPU memcpy）。

### 2. 形狀

`R_d = Σ Tc_s`（k1 時每槽 Tc=1 或 2）≤ 8；MTP 列 buffer 同 §4 的 8 列配置；`HROWS` 每槽 16 列已足（`nc_engine.mm:2844`）。

### 3. 驗收重點

草稿 ID、`PROXY_CTX` 更新、MTP ring 內容必須與逐槽版本逐位元相同；否則接受率會漂移、A/B 失真。

---

## 兩者共同的 A/B 與測試（詳細矩陣見 07）

| 測項 | 臂 | 條件 | 判定 |
|---|---|---|---|
| S8-0 kernel 成本 | 同槽 T=1,2,4,8（X0 harness 延伸），補丁前後 | 4K、200 次 P50 | T8 ≤ 30 ms（停止線）；≤ 21 ms 才能期待 250 |
| 批次不變性 | 同一槽輸入，單獨／與 1、3 個他槽同批 | greedy、固定 seed | logits 逐位元相同（S8-2） |
| 單槽 | XSV off vs on（只 1 槽 → 走舊路徑） | 4×256 | 完全相同、速度不退 |
| 雙槽 | off vs on | 2×256 | 文字一致；總量 ≥ +35%（模型） |
| 四槽 | off（cohort on）vs XSV on | 4×256、4×1024 | 文字一致或僅捨入級分歧；總量 ≥ 165（停止線）、目標 200～250 |
| 長上下文 | 4K/32K/128K/256K 混合、4×256K | 各槽 KV/indexer/GDP hash | 與單跑一致；記錄總量 |
| Vision 併發 | 4 text＋1 CPU Vision（R6 overlap 情境） | 7 圖 fixture | 圖片答案與首 token logits 不變；text P95 token 間隔 ≤ 1.5× |
| 取消／閒置 | 飛行中取消、1→4→1 槽 | | 其他槽 token 不變；無毒化 |
