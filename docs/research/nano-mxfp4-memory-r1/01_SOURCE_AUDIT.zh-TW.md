# 01 源碼逐段核對（`engine/src/nemochonk/pack/metal/nc_engine.mm`）

行號以 `232fbce47`（MXFP4）為準；IQ3 指 `84ee8fdb`（= `d183c6d`）。兩版以函式為單位 diff。

## A. 權重映射

| 位置 | 內容 | 記憶體性質 | 與 IQ3 差異 |
|---|---|---|---|
| `load()` 1066–1084 | 主檔 `open`→`mmap`。檔名以 `-00001-of-00002.gguf` 結尾時強制 `PROT_READ, MAP_SHARED`（`named_split`），否則看 `NC_MAP_RO`。 | 檔案頁（UBC），乾淨、可被核心回收（除非被駐留機制釘住） | IQ3 只看 `NC_MAP_RO`（IQ3 964–968） |
| `load_gguf()` 535–551 | 第二分片同樣 `PROT_READ, MAP_SHARED`，`gguf_shard2` 以 shared_ptr 持有，宣告在 GPU buffer 之前（236–237）以保證解構順序 | 同上 | 新增 |
| 534、549 `parse()` | 讀兩個分片的 header／KV／tensor 表；`header_limit` 64 MiB | 只碰 header 頁（含 tokenizer 陣列） | 驗證更嚴，記憶體無差 |
| 2948–2960 `load_mtp()` | DMTP pack 依 `NC_MAP_RO` 映射；8080 以 `NC_MAP_RO=1` 執行（MXFP4 CLI 閘門 5934–5941 強制）→ `MAP_SHARED` | 檔案頁 1.002 GiB | 相同 |

結論：MXFP4 的主權重兩個分片都是唯讀共享映射；你的原生探針 private pages=0、dirty=0 與源碼一致。r0 的 H1（MAP_PRIVATE 被 COW 成匿名）在 MXFP4 路徑**不可能發生**，對 IQ3 路徑則取決於當時是否設 `NC_MAP_RO=1`。

## B. Trunk：`sec1`

| 位置 | 內容 |
|---|---|
| 569–571 | `NC_REPACK`；MXFP4 CLI 閘門強制 `NC_REPACK=0`（5934–5941），所以 `repack_trunk=false` |
| 590–608 `plan_raw` | `repack_trunk=false` → `rp=0` → `dst_code==src_code`、`dst_bytes==src_bytes`：**trunk 是逐位元組複本** |
| 611–620 `plan_synth`、622–641 `plan_hc_mix_diag`、`ssm_a`/`ssm_conv1d` 合成 | 少量必須在 host 改寫的張量（A_log、conv1d 重排、HC 對角） |
| 693–697 | GDN 層 `wk`/`wv`/`wbeta` 以 `perm_hh` 重排列（必須複製） |
| 742–745 | `sec1 = nb(sec1_cursor)`：`newBufferWithLength` 匿名 Shared buffer，並經 `nb()` 加入 Residency Set（1295） |
| 766–797 | 逐張量 `memcpy(sec1_ptr + dst_off, src_base + src_off, src_bytes)` → **讀遍全部非專家來源檔頁（約 5.09 GiB），之後沒有任何 `madvise`／`msync`** |
| 799–813 | trunk GPU repack（`NC_REPACK=0` 時 `trunk_rp_jobs` 為空，`rp_stage` 不配置） |

載入後再無程式讀取 GGUF 映射的 trunk 區：全檔搜尋 `map +`／`gguf_shard2`／`r->base`，載入後只剩 no-copy chunk 指向映射（1093、1153 屬於 `.strata` 路徑）。所以 trunk 來源檔頁在 load 結束後**沒有用途**，卻一部分被 chunk 涵蓋而常駐、一部分留在快取裡。

## C. 專家：`sec4_chunks`

| 位置 | 內容 |
|---|---|
| 819–857 | 56 個 expert tensor 的計畫。MXFP4 每專家 up 與 down 都是 1,671,168 B；28 層 × 2 × 512 × 1,671,168 = **44.625 GiB** |
| 860–885 | `NC_REPACK>=2` 才 repack 專家；MXFP4 為 0，全部走 raw |
| 900–941 | repack 路徑（本案不執行）。其中 938 的 `madvise(MADV_DONTNEED)` 在 Darwin 只把頁移到 inactive，**不會變成 free**（r4 01 §5）；861 的註解高估了它 |
| 945–980 | raw 專家 chunk：依「分片、檔案位移」排序；**只要累計跨度 ≤ `raw_chunk_cap`（min(maxBufferLength, 16 GiB)）就一路合併**（960–968 的 `cand_end = max(c_end, need_end)`），不檢查兩個專家張量之間夾了什麼。結果：4 個 chunk、跨度 47.290 GiB，其中 2.665 GiB 是夾在中間的 trunk／norm／router 等非專家位元組 |
| 969–973 | `newBufferWithBytesNoCopy(first_raw->base + c_start, c_end − c_start)` 並 `addAllocation` 到 Residency Set |
| 982–1007 | `sec3` 專家目錄：每專家記錄 `chunk.gpuAddress + chunk_off + e × per_exp`。chunk 怎麼切只影響這裡的位址計算 |
| 1019–1023 | `resset commit` → `requestResidency` → `[q addResidencySet:resset]`（只掛 owner 的 queue） |
| 1387–1392 `mark_sec4_used` | 每個新 encoder 對每個 chunk 呼叫 `useResource`（子槽的 queue 沒掛 Residency Set，靠這裡） |

IQ3 的同一段邏輯相同（只差分片條件），所以 IQ3 也有 chunk 夾帶 trunk。由 READY 反推，IQ3 chunk 跨度約 35.46 GiB（DERIVED）。

## D. Residency Set

- 建立：561–566（容量 256）。加入者：`nb()` 配置的所有 owner buffer（1295）、raw 專家 chunk（973）、DMTP 的 no-copy（2968）。
- `requestResidency`：1021、3099/3120（DMTP proxy 後再 commit 一次）。
- 子槽：`make_execution_slot`（3815–3880）新建 queue，**沒有** `addResidencySet`；`s.nb()` 因 `s.resset==nil` 不加入集合。子槽的權重常駐依賴 `useResource`。
- ~~觀察：wired 只 4.59 GiB，而 chunk 跨度 47.29 GiB，所以 no-copy 檔案頁並沒有整批被計為 wired。~~ [更正 2026-12-25：Census v2 實機取樣顯示 GPU 釘住期間模型頁會改計 Wired（最高約 70.5 GiB），見 06 §B。]它們被 GPU 使用時是否可被核心收回、收回後 GPU 如何重新取得，Apple 未公開；本報告不對此下結論（NOT_VERIFIED）。這也是 S2 只釋放「確定沒有任何 no-copy buffer 涵蓋」的頁的原因。

## E. 每槽配置

- `alloc_scratch` 1299–1349、`alloc_fast` 2242–：兩版只差 `SMGRP` 64×24 → 80×24 個位元組，其他相同。
- `ikc[lid] = nb(maxctx × 128 × 2)`（1328）：Indexer K 為 FP16，8 個 DSA 層 × 262,144 × 256 B = 512 MiB／槽，4 槽 2 GiB。
- `kc`/`vc` 依 `dsa_kv_row_bytes()`：Q4_0 時 144 B/token。
- `nb()` 1282–1297：>4 MiB 的 buffer 不 memset（按需歸零頁）；所有 owner buffer 加入 Residency Set。
- `make_execution_slot` 3815–3880：權重 handle（sec1/sec3/sec4_chunks/DMTP）共用，`NC_SLOT_MAIN/MTP/PROXY` 巨集（3768–3779，兩版相同）列出的 buffer 每槽各一份；`audit_execution_slot` 驗證權重共用、可寫者互斥。**沒有任何權重被每槽複製**。
- 你量到「其他三槽 13.279 GiB 兩版相同」與源碼一致。每槽 4.426 GiB；r0 帳本 FP16 6.005 GiB/槽減 Q4 節省 1.4375 GiB/槽 = 4.567 GiB，差 0.14 GiB 是 `nano_mem_ledger.py` 以 a113f4a7 為準、本版 R8 小 buffer 增減，量級可忽略。

## F. DMTP、Vision

- DMTP（2929–3125）：兩版函式相同。no-copy 包 `sec1` 與 `build_chunked_sec4` 的 chunk，`mtp_hot_experts=512`（ws≥36 GiB）全部專家 zero-copy；INT8 ring W=16384。
- Vision：`NcPixtralSource::open_header` 只讀 header；影像編碼時才建暫存（r0 帳本：不常駐、單一 lease）。兩版相同。

## G. MXFP4 獨有：執行期 MSL 編譯

- 1034–1045：`r8_runtime_msl_text` 非空時 `newLibraryWithSource`（MSL 4.0、fastMath 關），8080 的 MXFP4 一定走這裡（5934–5953：`NC_MXFP4_METAL_SOURCE` 必填且 SHA 鎖定）。IQ3 走 `newLibraryWithURL`（IQ3 937）載入預編 metallib。
- 影響：每次啟動都要由系統的 Metal 編譯服務（MTLCompilerService，獨立程序）編譯約 336 KB 的 `nc_kernels.metal`，再建 PSO。該程序的匿名記憶體**不算在 8080 footprint**，並可能留下 Metal shader cache 檔。
- 這是「其他程序匿名 +6.11 GiB」在源碼裡唯一找得到的版本差異，但大小**完全未量**（HYPOTHESIS）。E0 要量 MTLCompilerService 在 8080 READY 後的 footprint 與存活時間。

## H. 准入

- 5120–5143：多槽准入；reserve = 8 GiB + vision budget（2 GiB）= 10 GiB。
- 5298–5310：`native_multi_ready_gate`，limit = min(cap, effective_ws, recommendedMaxWorkingSetSize)。README 的實值：actual 76,143,673,344、reserve 10,737,418,240、limit 91,268,055,040 → **餘裕 4.086 GiB**。
- `currentAllocatedSize` 把 no-copy chunk 全長算進去，所以 chunk 夾帶的 2.665 GiB 直接佔准入額度。

## I. Reclaim（main `3066cd0`，`terminal/serve/server_parts/mac_filebacked_reclaim.py`）

- 44–63 `DEFAULT_PROTECT`：`scan_dirs=["~/Movies"]`、`model_dirs=[]`、`discover_roots=[]`；隱私資料夾（Desktop、Documents、Downloads…）一律不開。
- 283–298 `_plan_locked`：普查對象＝有程序映射的檔＋learned 清單＋Spotlight（≥256 MiB）＋上述資料夾。
- `serve/fbr/fbr_plan.py` `classify`：在 `protected_path_prefixes` 下 → P；被 strata 等受保護程序映射 → P；未映射、未開啟、乾淨 → C（唯一可回收類）。
- 含意：切換後不再映射的舊 IQ3 GGUF，只有在被 Spotlight／learned／`model_dirs` 找到、且不在受保護前綴下時才會成為 C。若 `protect.json` 以資料夾保護 Strata 模型（r4 D-R4-2 的建議做法），它就是 P，Reclaim 永遠放不掉。實際設定在 Mac 上，本輪看不到（NOT_VERIFIED）。
