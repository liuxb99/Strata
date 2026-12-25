# 04 修復計畫與程式位置

所有程式片段都是**草案**：本輪未編譯、未套用。實作請開新分支（例如 `exp/nano-mxfp4-mem-s0s1s2`），從 `232fbce47` 起，不動 main 與 8080。每一步都有環境變數開關，預設等於現況，方便 A/B。

## 步驟 0：E0 唯讀普查（不改程式）

在 8080 MXFP4 idle 時，用 main 已有的工具：
1. `terminal/serve/fbr/fbr_census`（`--scan` 加上模型資料夾、HF cache 資料夾），輸出逐檔 resident／dirty／誰在映射。
2. 對 8080 PID 取 `footprint` 與 `vmmap -summary`（vmmap 可能短暫暫停目標程序，需你核准時段）。
3. 列出 MTLCompilerService 等程序的 footprint（8080 READY 後立刻一次、10 分鐘後一次）。

判定：H-A 成立 ⇔ 舊 IQ3 GGUF resident 佔「非 8080 檔案快取增量」的大部分；H-D 成立 ⇔ MTLCompilerService 佔匿名增量的大部分。

## 步驟 1：R1 Reclaim 設定（不改程式）

`~/.../protect.json`（`mac_filebacked_reclaim.py` 182–209 讀取）：
- 若目前以 `protected_path_prefixes` 保護整個 Strata 模型資料夾：改成不列入。8080 映射中的分片仍因 `protected_process_names` 含 `strata` 而固定為 P 類（`fbr_plan.py classify`），不會被動到。
- 把模型資料夾加到 `model_dirs`，讓未映射的舊檔一定被普查到（不依賴 Spotlight）。
- 若 E0 發現 H3 會再讀的檔也在同一資料夾，改用 `h3_warm_path_prefixes` 精確列出。
驗收：Reclaim 預覽（唯讀）的 `topCandidates` 出現舊 IQ3 檔、不出現任何 MXFP4 分片與 DMTP；正式回收只逐檔失效該檔。

## 步驟 2：S0 常駐量測（`nc_engine.mm`）

位置：`load_gguf()` 尾端 1019–1023 之後；`native_multi_ready_gate` 5306 之前再量一次。
```objc
// read-only: mincore on our own mapping never faults a page in
static uint64_t nc_resident(const uint8_t* b, uint64_t len, uint64_t page) {
    std::vector<char> v(size_t((len + page - 1) / page));
    if (mincore((void*)b, size_t(len), v.data()) != 0) return UINT64_MAX;
    uint64_t n = 0; for (char c : v) n += (c & MINCORE_INCORE) ? 1 : 0;
    return n * page;
}
// per shard: mapped, resident, resident inside sec4 chunk spans, resident outside
fprintf(stderr, "[metal] weight-resident shard=%u mapped=%llu resident=%llu in_chunks=%llu outside=%llu\n", ...);
```
需要在 `Engine` 保存每個 raw chunk 的（分片、c_start、c_end）。`nano_weight_receipt.py` 解析這行，填入現在固定為 `None` 的 `weightPhysicalResidentBytes`。

## 步驟 3：S1 精確 expert chunks

位置：`load_gguf()` 952–968。只改合併條件：
```cpp
while (rpos < raw_idxs.size()) {
    const RawT* r = eplans[raw_idxs[rpos]].raw;
    if (r->shard != first_raw->shard) break;
    const uint64_t r_beg = (r->off / page) * page;
    if (exact_chunks && r_beg > c_end) break;          // NEW: never wrap non-expert bytes
    const uint64_t need_end = std::min(map_aligned_end, align_up_page(r->off + r->bytes));
    const uint64_t cand_end = std::max(c_end, need_end);
    if (cand_end - c_start > raw_chunk_cap) break;
    c_end = cand_end; ++rpos;
}
```
`exact_chunks = getenv("NC_EXACT_CHUNKS") && atoi(...) == 1`（A/B 用，驗收後改預設）。
`r_beg > c_end` 表示中間至少隔一整頁；隔不到一頁的兩張量本來就共用邊界頁，合併不夾帶非專家資料。
`sec3` 目錄（982–1007）用 `chunk_id`／`chunk_off` 計算位址，不需改。

`mark_sec4_used`（1387–1392）改成一次呼叫：
```objc
// built once after load: std::vector<__unsafe_unretained id<MTLResource>> sec4_res;
[enc useResources:sec4_res.data() count:sec4_res.size() usage:MTLResourceUsageRead];
```
`make_execution_slot`（3836）複製 `sec4_chunks` 時一併複製 `sec4_res`。Residency Set 容量 256（563）足夠 56＋其他 buffer；載入 log 會印 chunk 數。

預期：load log 的 chunk 數 28～56；READY −2.665 GiB（±0.002）；輸出位元相同。

## 步驟 4：S2 釋放 trunk 來源檔頁（S1 之後）

位置：`load_gguf()` 尾端，`alloc_fast()`（1018）之後、`resset commit`（1020）之前。條件：`NC_TRUNK_SRC_RELEASE=1` 且 S1 已生效（否則拒絕執行，因為現行 chunk 涵蓋 trunk）。
```cpp
// For each shard: pages in [align_up(data_start), map_end) not covered by any raw expert chunk.
// header pages (tokenizer metadata) are kept. Partial pages shared with a chunk are kept.
for (auto [base, beg, end] : uncovered_ranges) {
    if (msync(base + beg, size_t(end - beg), MS_INVALIDATE) != 0) { /* log errno, keep going */ }
}
fprintf(stderr, "[metal] trunk-source-release ranges=%zu bytes=%llu resident_before=%llu resident_after=%llu\n", ...);
```
依據：`msync(MS_INVALIDATE)` 只丟乾淨頁、wired 頁不動、檔案內容不變（r4 01 §3 的 XNU 原始碼查核；main 的控制檔實測 2.00 GiB／7.73 s）。檔案是唯讀共享映射，不會有 dirty 頁。
注意：失效作用在檔案物件上，任何其他程序若正在讀同一分片的 trunk 區，會改成重新讀檔（正確性不受影響）。

預期：分片 resident 從約 49.7 降到約 44.63（專家＋header＋邊界頁）；strict free 增加量＝釋放前仍常駐的 trunk 頁；長跑 30 分鐘內這些範圍的 resident 維持接近 0（證明沒人讀它們）。

## 步驟 5：S3 離線 metallib（只在 E0 證實 H-D 時）

- 用正式工具鏈把 SHA 鎖定的 `nc_kernels.metal` 以 MSL 4.0、`-fno-fast-math` 預編成 metallib，metallib 本身也 SHA 鎖定；CLI 閘門（5934–5953）新增「MXFP4 metallib」分支，原執行期編譯路徑保留作對照。
- 等價驗收：`test_nc_gguf_mxfp4_metal.mm` fixture exact；全 forward 在固定 prompt 上 logits 位元相同。

## 步驟 6：P1 共用 prefill 工作區（沿用 r0 設計）

- 每槽保留 T≤16 的 decode 暫存；`NC_SLOT_MAIN`（3768–3773）中只在 T>8 prefill 使用的 buffer（HQ/AQ/AHQ/AQH/AHQH、SCORES、PROJ、CO、HD/HDH 等，r0 02 §C 有清單）改由 owner 持有一份工作區，`run_serve_protocol` 在 T>8 forward 前取得 lease、完成後歸還。
- `make_execution_slot` 的 `NC_FRESH` 跳過這些 buffer；`audit_execution_slot` 改成「工作區唯一、同一時間只有一個持有者」的斷言。
- MPS lazy（XHH/WHH/WHF，3805–3812、3858–3863）一併移入工作區。
- 預期：READY −9.068（P=1）；decode tok/s 不變；四槽同時 prefill 時 TTFT 上升（需你給上限，U-MX4）。

## 步驟 7：P4 DMTP 回滾歷史

- `RHIST`／`CHIST`（3039–3040）目前固定 8 個位置。改為 `k_max + 1`，`k_max` 取 8080 實際的 DMTP 草稿長度。先確認 8080 的 k；k=1 省 0.708 GiB（4 槽）。

## 不做

- 不改 main、不改現役 8080、不改 85 GiB 准入、8 GiB reserve、Vision 預留、四槽 256K、NC_TMAX 2048。
- 不用 purge／memory_pressure／重啟冒充回收。
