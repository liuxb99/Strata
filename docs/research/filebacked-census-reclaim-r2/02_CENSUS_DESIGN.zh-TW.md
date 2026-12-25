# 02 原生逐檔清點（Census R2）設計

目標：回答「這台 Mac 的檔案頁到底是誰的、有多少、哪些真的能還」，而且同一個實體頁只算一次。沿用 `fbr_census`／`fbr_plan`，不新增工具、不新增常駐程序。

## 1. 身分與去重規則

| 層 | 鍵 | 理由 |
|---|---|---|
| 檔案頁 | `(st_dev, st_ino)` | UBC 以 vnode 為單位；同一 inode 的硬連結、firmlink（`/System/Volumes/Data/...` 與 `/...`）、多個程序的映射都是同一批頁。現行 `cand_cmp` 已按此去重（`fbr_census.c` 主迴圈）。 |
| APFS clone | 不同 inode | clone 共用磁碟 extent，但各自有 page cache，是**不同**實體頁，必須分開算（不是重複）。 |
| 映射物件 | `pri_obj_id`（`proc_regioninfo`，`xnu bsd/sys/proc_info.h`；`osfmk/vm/bsd_vm.c:1128` 由 `top.obj_id` 填入） | 同一 boot 內穩定。用來：①對「打不開的檔」以 region 端常駐量去重（同物件取各程序的最大值，是下限）；②匿名共享記憶體跨程序去重。 |
| COW 私有副本 | `pri_shadow_depth>0` 或 `pri_pages_shared_now_private>0` 或 `pri_private_pages_resident>0` 在檔案 region 上 | 這些是「內容來自檔案、但已是匿名」的頁（r0 的 H1）。算在匿名，**不算**檔案頁；在 Monitor 列為「檔案映射的私有副本」。MXFP4 路徑兩分片都是 `MAP_SHARED/PROT_READ`，應為 0（R1 01 §A）。 |
| Metal no-copy | owner manifest 的 `(dev,ino,offset,length)` | 與檔案頁是同一批實體頁；`currentAllocatedSize`、`allocatedSize` 永遠不加到實體帳。 |

## 2. 資料來源（全部唯讀，不走目錄）

1. **host 計數**：沿用 `fbr_read_vm`，加 `vm.page_reusable_count`（`vm_page_stats_reusable`）與 `vm.compressor_*` 現有欄位。
2. **程序 region 掃描**（擴充 `fbr_scan_processes`）：每個 region 多記 `obj_id, share_mode, shadow_depth, private_resident, shared_resident, dirtied, user_tag, user_wired_count, prot`。匿名 region 也記（以 `user_tag` 分類：`VM_MEMORY_IOACCELERATOR`、`VM_MEMORY_MALLOC_*`、`VM_MEMORY_IOKIT` 等），但**只輸出彙總**，不輸出位址。
3. **開啟檔**：沿用 `PROC_PIDLISTFDS`。
4. **Owner manifest**（新，見 03）：Strata 引擎宣告它擁有、依賴、可放的資源。這是「現役模型 vs 閒置舊模型」的唯一可信來源，取代名稱猜測。
5. **檔名候選**：learned.json、Spotlight（≥256 MiB）、`model_dirs`，再加 **Strata 自己的模型登錄**（`strata launch` 的 data dir 下已知模型檔與歷史版本，只列檔，不走樹）。
6. **逐檔駐留**：沿用 `residency()`（mmap PROT_READ MAP_SHARED＋mincore，1 GiB 視窗，不讀資料）。

## 3. 每檔欄位與分類

每檔輸出：`dev, ino, size, resident, modified, refOther, users[] (pid, mapped, writeOpen, objId)`, `access`（`OPENED` / `REGION_ONLY` / `NOT_SEEN`）, `owner`（manifest 的 resourceId 或 null）, `class`, `name`（見 06 的隱私規則）。

分類（取第一個成立者；`fbr_plan.classify` 改成這張表，舊字母保留為別名以免回執格式斷裂）：

| R2 類 | 舊 | 條件 | 可回收 |
|---|---|---|---|
| `SYSTEM` | X | 系統路徑（sealed volume、dyld cache…）。**R2 改為照量不照收**：現行完全不量，造成 E0 的未歸因偏大 | 永不 |
| `ACTIVE_MODEL` | P | owner manifest 宣告 `ACTIVE` 或 `ACTIVE_CLOSED` 的檔（含 8080 兩分片、DMTP、vision projector） | 永不（只有 owner 能對自己宣告 `RELEASABLE_RANGES` 的範圍動手，見 05） |
| `PROTECTED` | P | protect.json 的程序名／路徑；c083dd9 的同資料夾與 `.gguf` 規則保留作為**後備**，manifest 存在時以 manifest 為準 | 永不 |
| `H3_WARM` | W | H3 模型前綴 | 不（只把成本挪到 H3） |
| `OTHER_ACTIVE` | M | 被未受保護的活程序映射 | 不由 Reclaim 動；只有該程序正常結束後重清點 |
| `WRITE_OPEN` | B | 被寫入開啟 | 不 |
| `OPEN_RO` | O | 被唯讀開啟 | 不 |
| `DIRTY` | D | 有 modified 頁 | 不 |
| `IDLE_MODEL` | C | **新**：模型類檔（manifest 歷史、Strata 模型登錄、或已知權重副檔名 `.gguf/.safetensors/.strata/.bin` 且 ≥256 MiB），無任何程序映射或開啟，且不是 `ACTIVE_*` | 是（逐窗口 MS_INVALIDATE） |
| `GENERAL_CACHE` | C | 其他無人使用、乾淨的檔 | 是 |
| `REGION_ONLY` | — | 打不開（EPERM、隱私路徑、逾時）但有程序映射：用同 `obj_id` 的最大 `pri_pages_resident` 當**下限** | 永不（看不到全貌） |

`IDLE_MODEL` 與 `GENERAL_CACHE` 在回收上同樣處理，分開只是為了 Monitor 能告訴你「舊模型還佔多少」。

## 4. 宿主帳本（不重複計帳）

vm_stat 的分區（`mac_memory_ledger.parse_ledger` 已驗 `anonymous + file_backed == active + inactive + speculative`）：

```
total = strictFree + fileBacked(pageable) + anonymous(pageable) + wired(含 throttled) + compressorOccupied + other
speculative ⊂ fileBacked + anonymous        （vm_stat 的 speculative 頁同時被算在這兩桶裡）
已佔用 O = total − strictFree − speculative  （跨分類不變的量；05 的回收判準只用它）
```

檔案頁在兩個桶：`fileBacked`（可分頁）與 `wired` 的一部分（被 GPU／IOKit 釘住）。`mincore` 兩者都回 INCORE，分不出來。R2 的作法：

1. **靜止樣本（QUIESCENT）**：owner manifest 回報「最後一個 command buffer 完成距今 ≥ 2 s 且沒有 slot 在工作」時取樣。此時模型頁應已回到可分頁佇列（HYPOTHESIS，由 E-W1 驗）。只有靜止樣本可以算精確的未歸因量：
   `unattributedFile = fileBacked − Σ resident(去重後所有被量到的檔)`，應 ≥ 0。
2. **工作中樣本（ACTIVE）**：只給區間：
   `max(0, fileBacked − Σresident) ≤ unattributedFile ≤ fileBacked − max(0, Σresident − wired)`
   並把 `class=ACTIVE_MODEL` 的 resident 標成「可能 wired」。Monitor 顯示區間，不顯示單點。
3. **負值**：靜止樣本仍出現負的未歸因（Σresident > fileBacked）時，判 `WIRED_FILE_PAGES_PRESENT`，代表有檔案頁在非 GPU 原因下被釘住（mlock、IOKit），寫進回執，不吞掉。

## 5. 覆蓋率（必須和 GiB 一起顯示）

| 層 | 定義 | E0 對應 |
|---|---|---|
| `pidsReadable / pidsTotal` | region 可讀的程序 | 242 denied（多半是 root 或其他使用者的系統 daemon） |
| `filesOpened / filesSeen` | 能開檔量 mincore 的檔 | 187 open errors |
| `regionOnlyBytes` | 打不開但有 region 下限 | 新 |
| `systemMeasuredBytes` | 系統檔被量到的部分 | 新（現行為 0） |
| `unattributedFile`（點值或區間） | §4 | 13.446 GiB |
| `coverageRatio` | `(Σresident 去重) / fileBacked`（只在 QUIESCENT 給值） | 52.374/(52.374+13.446)=0.80 |

未授予 root。看不見的部分照實顯示為「權限不足」，不推估。是否另開一次性 root 唯讀清點（例如 `sudo` 執行同一個二進位、只輸出彙總）列為使用者閘門 U-CR2-5，預設不做。

## 6. 資料格式 `strata.memcensus/2`（JSONL，向下相容 R4）

```jsonc
{"type":"vm","tag":"census_start", ... 既有欄位 ..., "reusable_pages":N}
{"type":"host","osversion":"...","pageable_external_sysctl_pages":N}
{"type":"owner","resourceId":"nano.shard1","kind":"model_shard","dev":..,"ino":..,"state":"ACTIVE","releasable":[]}
{"type":"file","dev":..,"ino":..,"size":..,"resident_bytes":..,"modified_bytes":..,"access":"OPENED|REGION_ONLY",
 "region_resident_max_bytes":..,"obj_ids":[..],"users":[{"pid":..,"name":"..","mapped":1,"write_open":0}],
 "owner":"nano.shard1|null","path":"(只在本機 census 檔裡；HTTP 不輸出)"}
{"type":"anon","tag":"IOACCELERATOR","resident_bytes":..,"private_bytes":..,"processes":N}   // 只有彙總
{"type":"cow","resident_private_bytes":..,"regions":N}                                       // 檔案映射的私有副本
{"type":"summary", ... 既有欄位 ..., "sample_state":"QUIESCENT|ACTIVE|UNKNOWN",
 "unattributed_file_low_bytes":..,"unattributed_file_high_bytes":..,"system_measured_bytes":..,
 "region_only_bytes":..,"coverage_ratio":..}
```

舊讀者（`fbr_plan.load`、`reclaim_observation`）只看 `type` 與既有鍵，新增鍵不影響。

## 7. 成本與安全

- 每檔 mmap＋mincore 不讀資料；1 GiB 視窗限制 VA。系統檔改為「量」會多開數百個檔：只開 `region` 掃描裡**已經被映射**的系統檔（不走 `/System`），上限 2,000 檔、總時限沿用 `--budget-s`。
- 開檔一律 `fbr_open_timed(…, 1500)`；隱私路徑永不開。
- 不走目錄，`--max-walk-entries` 預設保持 40,000，`discover_roots` 預設空（3066cd0 的教訓）。
- census 對其他檔仍是「讀」：mincore 不改 LRU（XNU `mincore` 只查 page 狀態），但 `open()` 會讓 vnode 不被回收；不會造成釋放，最多讓已開 vnode 延後回收。NOT_VERIFIED：census 前後對照檔的駐留不變（驗收 A1）。
