# 01 證據與源碼核對

標記：**SOURCE** 源碼可證（附檔案與行號）；**MEASURED** 實機讀數（使用者或小豆提供，本輪未重跑）；**DERIVED** 兩者算術；**HYPOTHESIS** 推測；**NOT_VERIFIED** 待實測。

## 1. 現有工具做了什麼（main `3066cd0`）

| 元件 | 位置 | 做什麼 | R2 要補的洞 |
|---|---|---|---|
| `fbr_common.h` | `terminal/serve/fbr/fbr_common.h:114` `fbr_scan_processes` | 每個可讀 pid 走 `PROC_PIDREGIONPATHINFO`，只留下有路徑的 region 的 dev/ino/pid/`pri_pages_resident`；再走 `PROC_PIDLISTFDS` 找開啟中的檔與寫入旗標 | 沒記 `pri_obj_id`、`pri_share_mode`、`pri_shadow_depth`、`pri_private_pages_resident`、`pri_user_tag`；匿名 region 全丟 |
| `fbr_census.c` | `:95` `residency()` | 對每個 (dev,ino) 開檔，1 GiB 視窗 `mmap(PROT_READ,MAP_SHARED)`＋`mincore`，數 INCORE／MODIFIED／REFERENCED_OTHER；不讀資料 | `mincore` 分不出 wired；系統路徑（`fbr_path_excluded`）連量都不量；隱私路徑或 `open` 失敗的檔整個消失，沒有下限 |
| `fbr_census.c` | `:215` summary | `unattributed = vm file-backed − examined resident` | 這個減法在 GPU 工作中會變負或失真：被 GPU 釘住的模型頁在 mincore 是 resident，在 vm_stat 卻算 Wired（見 §3） |
| `fbr_plan.py` | `:44` `classify` | X/P/W/M/B/O/D/C 八類，只有 C 可回收 | 「現役模型」與「閒置舊模型」用名稱與路徑猜；c083dd9 只能把整個資料夾和所有 `.gguf` 加保護 |
| `fbr_evict.c` | 全檔 | 逐檔 `msync(MS_INVALIDATE)`，預設 dry-run，`--execute` 要 lease | 檔與檔之間才檢查預算；Dec 24 實機請求 8 GiB，兩檔掉了 37.81 GiB（`research/reclaim-window-budget-r2-20261224 @d8d1dd1` 已有逐窗口修正，**未合入 main**） |
| `mac_filebacked_reclaim.py` | `:113` `reclaim_observation`、`:282` `_plan_locked`、`:458` `run_all` | plan → evict → 回執，只記 strict free 前後與 swapout | 回執只有「前／後」兩點；沒有「穩定後」、沒有 wired／anonymous／file-backed 的轉移矩陣、沒有對照組；`releasedBytes` 仍把 mincore 檔案駐留減少當主數字 |
| `mac_memory_admission.py` | `:56` `admission` | free＋spec＋purgeable＋floor 以上的乾淨快取＋Reclaim 候選＋壓縮額度 | `fileInUseBytes` 來自 census 類別，GPU 工作時被 wired 的模型頁會被重複計入 file-backed 與 wired |
| Monitor | Nano 線 `terminal/serve/server.py:9766`（`/metrics?memory_ledger=1`）、`server_parts/mac_memory_ledger.py`、`nano_weight_receipt.py`、`web/app.js:677,904,950` | 由 `vm_stat` 拆出 Free/Wired/Anonymous/Compressed/File-backed/Other；`fileBackedAssessment` 全部 NOT_VERIFIED；`weightPhysicalResidentBytes: None` 是留給 S0 的空位 | 沒有逐類 GiB、沒有模型名、沒有覆蓋率 |

Nano 線（`research/nano-mxfp4-*`，比 main 多 1813 commits、少 50）上的 `terminal/serve/fbr/*` 與 `mac_filebacked_reclaim.py` 與 main **位元相同**（`git diff main <branch> -- terminal/serve/fbr terminal/serve/server_parts/mac_filebacked_reclaim.py` 為空），差異只在 `server.py` 與 `app.js` 的 Monitor 段。所以 R2 對 census／Reclaim 的修改兩條線都適用；Monitor 與引擎 manifest 的修改落在 Nano 線（現役 8080 跑的那條）。

## 2. 引擎端（Nano MXFP4，`95f497a`＋P1 `c49a82f`）

| 位置（`engine/src/nemochonk/pack/metal/nc_engine.mm`） | 內容 | 記憶體性質 |
|---|---|---|
| 552–556 `load_gguf` 第二分片 | `mmap(PROT_READ, MAP_SHARED)`，`[metal] weight-map shard=2 shared-ro` | 檔案頁（UBC），乾淨 |
| 1140–1142 主檔 | 同上，`weight-map main=shared-ro` | 同上 |
| 3020–3022 DMTP | `weight-map dmtp5=shared-ro` | 同上，約 1.0 GiB |
| 571 / 1209 | `newResidencySetWithDescriptor` | — |
| 980 `sec4_chunks.push_back(buf)` | 專家 `newBufferWithBytesNoCopy` 指向檔案映射；S1 後 56 個 chunk | **與檔案頁是同一批實體頁**，Metal `currentAllocatedSize` 會把它算進去，但絕不能再加到實體帳 |
| 1025–1080（S1/S2 區塊） | S2：所有分片先量 `mincore` 與 modified=0，再對「完整、不被任何 no-copy chunk 涵蓋」的頁 `msync(MS_INVALIDATE)`；前後量測寫 `MXFP4_SOURCE_SPANS` | **owner 釋放自己持有、已確定不再用的頁**——這就是 R2 要推廣的模式 |
| 1345 `nb()` | owner buffer 一律加入 residency set；>4 MiB 不 memset | 匿名（GPU 私有／共享） |
| 1362 `alloc_scratch`、P1 `nc_prefill_*` | 每槽 scratch；P1 改成共用 bank，Retiring 狀態可回收 | 匿名 |
| 5370 `native_multi_ready_gate` | READY 時 `currentAllocatedSize` 准入 | 配置量，不是實體量 |

nc_engine 本身沒有 GPU keep-alive（keep-alive 在 `engine/metal/src/mtl_rt.mm:79–87`，是另一個引擎家族）。`mtl_rt.mm:79` 的註解記錄了 macOS 的行為：「約一秒沒有 command buffer，macOS 就放開這個程序的 GPU 配置」，工作中則保持 wired。

## 3. XNU：為什麼 File-backed 會一瞬間「掉」45 GiB 卻沒有變多 Free

來源：`apple-oss-distributions/xnu` main（2026-12-25 取得）。

1. `osfmk/kern/host.c:871`：`stat->external_page_count = vm_page_pageable_external_count + local_q_external_count`。vm_stat 的「File-backed pages」**只算還在可分頁佇列上的檔案頁**。（SOURCE）
2. `osfmk/vm/vm_resident.c:5340` `vm_page_wire()` 先 `vm_page_queues_remove(mem, TRUE)`，`:9931` 該函式把 `vm_page_pageable_external_count--`。頁被 wire 時離開 File-backed、進入 Wired；unwire 時反向。實體頁沒有變。（SOURCE）
3. Metal 在 GPU 工作期間把 residency set 與 no-copy buffer 的頁釘住；閒置約一秒後放開（`mtl_rt.mm:79` 的現場紀錄；Apple 未公開文件，**機制細節 HYPOTHESIS**）。

所以你量到的維護恢復瞬間：

| | 前 | 後 | Δ |
|---|---:|---:|---:|
| File-backed | 61.15 | 15.58 | −45.57 |
| Wired | 4.76 | 69.49 | +64.73 |
| Free | 17.55 | 17.06 | −0.49 |

（MEASURED）約 44.64 GiB 模型唯讀映射＋約 1 GiB DMTP 從「可分頁檔案頁」被搬到 Wired；Wired 再多出的約 19 GiB 是同一時間被釘住的 Metal 匿名配置（KV、scratch、prefill），它們同時離開 Anonymous。Free 只差 −0.49：**沒有任何實體頁被還回**（DERIVED）。這是 R2 驗收必須能自動判成 `CLASSIFICATION_SHIFT` 的標準案例（見 05 與 `reference/` 測試）。

推論：任何以「File-backed 下降」或「Wired 下降」當作回收成功的判準都是錯的。唯一跨分類不變的量是：

```
已佔用 O = total − (strict free + speculative)
真實釋放 = −ΔO，且在穩定後仍成立，且 Δcompressor、Δswapouts 沒有吃掉它
```

## 4. XNU：各個手段實際做什麼（細節見 04）

| 手段 | 源碼 | 對檔案頁的實際效果 |
|---|---|---|
| `msync(MS_INVALIDATE)` | `bsd/kern/kern_mman.c:1073`→`VM_SYNC_INVALIDATE`；`osfmk/vm/memory_object.c:164` `memory_object_lock_page` | wired 頁：不動（DONE）；乾淨頁：`pmap_disconnect`（**所有程序的映射**都斷開）後 MUST_FREE；髒頁：先寫回。所以對「別人正在映射」的檔做它，等於逼對方下次 page fault 重讀 |
| `madvise(MADV_DONTNEED)` | `kern_mman.c:1443`→`vm_map.c:16749` `VM_SYNC_DEACTIVATE` | 只移到 inactive，**不釋放**（r4 已指出；nc_engine.mm:944 的 repack 路徑用它，註解高估） |
| `madvise(MADV_FREE)` | `vm_map.c:16753` `VM_SYNC_KILLPAGES`；`vm_map.c:21357` | 只有物件 `ref_count==1` 且無 shadow（或非對稱複製且無 copy）時才 kill；共享的 vnode 物件通常走 `kill_pages = -1`，**什麼都不做** |
| `madvise(MADV_FREE_REUSABLE)` | `vm_map.c` `vm_map_reusable_pages` | 匿名記憶體用（malloc），對檔案映射不適用 |
| `MADV_PAGEOUT` | `kern_mman.c:1461` | 正式核心 `#if MACH_ASSERT` 以外回 ENOTSUP |
| `munmap` | — | 只拆映射；頁留在 UBC，變成「無映射的檔案快取」（下一輪 census 的 C 類），**不是釋放** |

## 5. 過去事故（R2 設計逐條回應）

| 日期 | 事故 | 根因 | R2 對策 |
|---|---|---|---|
| 12-23 | 走家目錄 ~810,000 次 lstat，2 GiB 對照檔 100%→0% | vnode 數到 `kern.maxvnodes` 被回收，快取跟著丟 | 不走目錄；只用程序 region、owner manifest、learned、Spotlight、Strata 模型登錄 |
| 12-23 | `~/Music` 的 db-shm 在背景 `open()` 卡住 | TCC 隱私決策 | 隱私路徑永不開；改用 region 端 `pri_pages_resident` 給下限，名稱不顯示 |
| 12-24 | 請求 8 GiB，實掉 37.81 GiB | 預算只在檔與檔之間檢查 | 併入 `d8d1dd1` 的逐窗口預算；回執記 `requestedBytes` 與實際差，超過 1 頁即 `OVER_BUDGET` |
| 12-24 | 0.84 GiB vision projector 被當成無人使用 | 引擎載入後關檔；census 只看「現在有沒有人開」 | owner manifest 宣告「已關檔但仍依賴」的檔（`state: ACTIVE_CLOSED`） |
| 12-25 | E0：913 檔 52.374 GiB 全是 mapped，未歸因 13.446，187 open errors，242 pids denied | 系統路徑不量、隱私路徑不開、root 程序看不到 | 系統檔「量但永不候選」；open 失敗改 region 下限；覆蓋率三層（見 02 §5） |
