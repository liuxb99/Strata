# 02 逐 Buffer 記憶體帳本（a113f4a7，4 槽 × 256K，TMAX 2048，DMTP5 k1，FP16 KV）

性質：由原始碼推導的**配置帳本**（Metal device allocation），用 `nano_mem_ledger.py --check` 對照既有 Mac 實測 6 個錨點，最大誤差 **0.28 MiB**。實際駐留（physical）、wired、file-backed 的拆分是**推論**，要 R1 在 Mac 上量。

## A. 對帳：模型與實測

| 錨點（既有實測，來源） | 實測 | 模型 | 差 |
|---|---:|---:|---:|
| B2 4×64K − 4×32K，每槽（NATIVE-B2） | 352.0 MiB | 352.0 MiB | 0 |
| B2 4×128K − 4×32K，每槽 | 1056.0 MiB | 1056.0 MiB | 0 |
| B2 4×256K − 4×32K，每槽 | 2464.0 MiB | 2464.0 MiB | 0 |
| B2 一個 32K 槽（TMAX 4096、無 DMTP） | 5649.3 MiB | 5649.4 MiB | +0.14 |
| **B4 a113f4a7 每多一槽**（device_after−before)/3 | **6004.7 MiB** | **6005.0 MiB** | +0.28 |
| Q4 部署：FP16 − Q4_0（4 槽） | 5888.0 MiB | 5888.0 MiB | 0 |

所以 64.83 GiB = **共享（owner 權重等）約 41.4 GiB + 4 槽 × 5.864 GiB（23.46 GiB）**。

## B. 共享部分（只有一份，owner 持有）

| 項目 | 大小 | 配置方式 | 駐留 | 生命週期 | 重複？ |
|---|---:|---|---|---|---|
| GGUF trunk 副本 `sec1` | 5.07 GiB | `nb()` 匿名 Shared buffer，memcpy 自 mmap | residency set 常駐 | 程序存活期 | **是**：同一批位元組也在 file cache（複製時讀入，可回收），且多數 block 內 trunk 位元組又落在專家 NoCopy chunk 範圍內 |
| 專家 NoCopy chunks `sec4_chunks` | 32.72 GiB 專家 + 推估 ~2.5 GiB 夾在中間的 trunk | `newBufferWithBytesNoCopy`（mmap，MAP_PRIVATE、可寫） | residency set 常駐 | 程序存活期 | 見 H1 |
| 專家目錄 `sec3` | 448 KiB | `nb()` | 常駐 | 存活期 | 否 |
| E8F / IQ 表、ONES768 | <40 KiB | `nb()` | 常駐 | 存活期 | 否 |
| DMTP pack（sec1 + 512 專家 939 MiB + sec3） | 約 1.0 GiB（檔案 1,075,544,064 B） | NoCopy（MAP_PRIVATE、可寫） | 常駐 | 存活期 | 見 H1 |
| `MTP_RES_MASK` | 16 KiB | `nb()` | 常駐 | 存活期 | 否 |
| Metal library / PSO / MPS kernel cache | 未知（driver 私有） | driver | — | 存活期 | 不在 currentAllocatedSize |
| Pixtral mmproj | 0（不常駐） | 每 tile 暫時 buffer + CPU vector | 只在編碼時 | 單一影像請求，vision lease 序列化 | 否 |
| Vision 准入預留 2 GiB | 0 配置 | 只是准入數字 | — | — | 不是配置 |
| CPU：tensor map、tokenizer、std::vector | <0.1 GiB（推估） | malloc | — | 存活期 | 否 |

「共享約 41.4 GiB」減去已知項（5.07 + 32.72 + ~1.0）剩約 2.6 GiB，與「專家 chunk 跨度內夾帶的 trunk」量級相符。**這是推論**；R1 的原生帳本輸出（每個 buffer 名稱、長度、類型）會給確數。

### H1（高影響、待證）：可寫 MAP_PRIVATE 映射被 GPU 常駐時，是否被 copy-on-write 成匿名頁
- 依據：GGUF 與 DMTP 都以可寫 MAP_PRIVATE 映射，再交給 Metal NoCopy 並 requestResidency。若驅動以可寫方式 wire 這些頁，macOS 會為私有映射做 COW，結果是**同一份權重在匿名（wired）與 file cache（乾淨）各一份**。
- 旁證：Q4 部署驗後系統 anonymous 68.97 GiB、file-backed 48.41 GiB（Q4-KV-MAC-DEPLOYMENT）。若專家仍是 file-backed，Nano 的匿名部分應只有約 23 GiB（trunk 副本 + 4 槽），其餘常駐程序很難再佔約 46 GiB 匿名。這只是旁證，不能當證據：系統 anonymous 統計是否含 wired、其他程序實際用量都沒分開量。
- 驗證法（R1）：對 Nano PID 看 `vmmap -summary` 與 GGUF 區段的 resident/dirty/swapped（dirty 大 = COW 成立）；`footprint` 的 phys_footprint；Reclaim plan 對 GGUF 的分類。注意 vmmap 讀取時可能短暫暫停目標程序，所以要在使用者核准的時段做。
- 若成立：改用 `PROT_READ, MAP_SHARED`（llama.cpp 在 macOS 上對 NoCopy 也是這樣用）可把約 35–38 GiB 的重複實體頁降成一份。device allocation 數字不變（NoCopy 本來就算一份），改變的是 anonymous / file-backed 的實際佔用。

## C. 每槽部分（每槽各一份，4 槽 = ×4）

| 群組 | 每槽 | 主要 buffer | 生命週期分類 | 能否共用/縮小 |
|---|---:|---|---|---|
| prefill 暫存 `main_scratch` | 2790.8 MiB | HQ/AQ/AHQ 各 320 MiB、SCORES 256 MiB、AQH/AHQH 各 160 MiB、PROJ 145、CO 132、HD/HDH 各 96… | **單次 forward 內暫存**（T>8 的 prefill、影像列） | 可：decode 只需 T≤8（DMTP 驗證 T≤4） |
| MPS lazy `XHH/WHH/WHF` | 166.3 MiB | WHH 116 MB 是權重反量化暫存 | 單次 forward 內，只在 M≥128 的 prefill | 可：搬到 prefill 工作區 |
| DMTP 與 T 相關 | 192 MiB | PAIR/PAIRH 各 48、U0/U1/HM/HFINP 各 24 | prefill catch-up 內暫存 | 可：搬到 prefill 工作區 |
| DMTP 回滾歷史 `RHIST/CHIST` | 241.5 MiB | 8 位置 × 32 GDP 層 | 單次驗證回合 | 可：只需 k+1 個位置 |
| DMTP ring、DLG、HROWS 等 | 8.5 MiB | MTP_KC/VC 各 4 MiB（16K ring INT8） | **跨請求狀態** | 已很小 |
| proxy head | 15.7 MiB | CODES 12.4 MiB（16384 固定 + 512 動態列） | 固定基底 + 跨請求動態列 | 基底可共用，省 ~45 MiB/4 槽，低優先 |
| GDP 遞迴狀態 `CONVALL/RECALL` | 30.2 MiB | 32 層 | **跨請求上下文狀態** | 不可縮；前綴共享時要快照 |
| DSA KV + indexer | 2560 MiB | 8 層 × (K 512 + V 512 + IK 256) B × 262144 | **上下文狀態，按 maxctx 全長配置** | 可：按實際 token 分頁；或量化 |
| 合計 | **5864.6 MiB** | | | |

decode 實際只需要：KV + GDP 狀態 + T≤16 的小暫存 + DMTP ring/歷史（2 位置）+ proxy = **約 2.66 GiB/槽**（FP16）。差額約 3.0 GiB/槽全部是 prefill 才用的暫存。

## D. 生命週期與重複配置總表

| 類別 | 4 槽合計 | 現況 | 問題 |
|---|---:|---|---|
| 權重 | ~38–41 GiB | trunk 複製一份 + 專家 NoCopy | trunk 位元組至多同時存在三處（sec1 匿名、chunk 內檔案頁、file cache）；H1 若成立專家也兩份 |
| 上下文狀態（KV、GDP、DMTP ring） | 10.2 GiB（FP16）/ 4.4（Q4） | 每槽按 256K 全長配置、常駐 | 短對話也佔滿；四槽相同前綴各存一份 |
| prefill 暫存 | 4 × 3.15 GiB | 每槽一份，常駐 | 同一時間通常只有一槽在 prefill，GPU 也只能有效跑一個大 prefill |
| 回滾歷史 | 4 × 0.24 GiB | 8 位置 | 最多用 4 個（k≤3），k=1 只用 2 個 |
| 影像 | 0 常駐 | 按需 + lease | 已是最佳 |

對齊與碎片：所有 buffer 頁對齊 16 KiB，約 90 個 buffer/槽，最多浪費 ~1.4 MiB/槽，可忽略。Metal Heap 目前沒用；碎片問題主要在 driver 內，currentAllocatedSize 量不到。

## E. 量測時的口徑（避免重複計算）

- **device allocation**（`currentAllocatedSize`）：NoCopy 檔案映射與匿名 buffer 都算，不代表實體頁。
- **phys_footprint**（task_vm_info）：程序的匿名 + 壓縮 + IOAccelerator 私有，**不含乾淨的檔案頁**。
- **file-backed resident**：GGUF/DMTP 映射區段的駐留頁，用 vmmap 分區段看；與 phys_footprint 不重疊。
- **wired**：系統層級，與上兩者重疊，不可相加。
- 規則：Nano 實際佔用 = phys_footprint + 其映射檔案的 resident（乾淨頁）；device allocation 只作配置帳本對照，不與上兩者相加。
