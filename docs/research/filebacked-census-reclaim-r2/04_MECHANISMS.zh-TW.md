# 04 macOS 原生機制：哪個能證明、哪個能釋放、什麼時候安全

判斷不看「mapped 與否」或「File-backed 與否」，看三件事：**誰擁有、頁的狀態（乾淨／髒／wired／被 GPU 涵蓋）、之後還有沒有人要讀**。

## 1. 觀測用

| 機制 | 能告訴我們 | 不能告訴我們 | R2 用法 |
|---|---|---|---|
| `mincore`（對自己 mmap 的 PROT_READ MAP_SHARED 視窗） | 每頁 INCORE／MODIFIED／MODIFIED_OTHER／REFERENCED_OTHER；不讀資料、不觸發 fault | 是否 wired；是誰讀進來的 | 逐檔駐留（現行）、owner 的 S0／S2 前後量測（`nc_engine.mm` S1/S2 區塊已用） |
| `proc_pidinfo(PROC_PIDREGIONPATHINFO)` | 每 region：`pri_pages_resident`、`pri_private_pages_resident`、`pri_shared_pages_resident`、`pri_pages_dirtied`、`pri_shadow_depth`、`pri_share_mode`、`pri_obj_id`、`pri_user_tag`、`pri_user_wired_count`（`xnu bsd/sys/proc_info.h`） | IOKit／GPU 的 wire；其他使用者與 root 程序（EPERM） | 去重（obj_id）、COW 副本、打不開檔的下限、匿名分類彙總 |
| `proc_pid_rusage(RUSAGE_INFO_V2)` | `ri_phys_footprint`、`ri_wired_size` | `ri_wired_size` 是否包含 IOGPU 為 Metal 釘住的頁：**未知**（E-W2） | 每程序足跡；8080 自己的 wired（現行 `_strata_wired`） |
| `host_statistics64(HOST_VM_INFO64)` | 全域分區；`external_page_count` 是**可分頁**檔案頁（`host.c:871`） | 每檔／每程序 | 宿主帳本、跨分類不變量 O |
| `MTLDevice.currentAllocatedSize`、`MTLResidencySet.allocatedSize` | 配置量（含 no-copy 檔案映射的全長） | 實體駐留 | 只用於准入；Monitor 標「配置量，不是 RAM」 |

## 2. 釋放用

| 機制 | 實際效果（源碼） | 什麼時候安全 | R2 定位 |
|---|---|---|---|
| `msync(MS_INVALIDATE)` | `kern_mman.c:1073`→`VM_SYNC_INVALIDATE`→`memory_object_lock_page`（`memory_object.c:164`）：wired 不動；乾淨頁對**所有** pmap `pmap_disconnect` 後丟回 free list；髒頁先寫回 | ①無人映射、無人開啟、乾淨的檔（C 類）；②擁有者對自己宣告、且不被任何 no-copy buffer 涵蓋的範圍（S2 模式）。**不可**對別人正在映射的檔、不可對 no-copy 涵蓋的範圍（GPU 的 DART 映射不在 pmap 裡，斷開後 GPU 的行為 Apple 未公開） | **主要手段**。逐窗口預算（`d8d1dd1`）。每窗口前後 mincore |
| `munmap` | 只拆映射；頁留在 UBC | 永遠安全，但**不是釋放** | 擁有者退場順序：先對自己宣告的範圍 MS_INVALIDATE（若確定沒有別人映射），再 munmap；census 會把剩下的頁看成 C 類 |
| `madvise(MADV_DONTNEED)` | `vm_map.c:16749` `VM_SYNC_DEACTIVATE`：移到 inactive | — | 不當作釋放；回執不得記為回收 |
| `madvise(MADV_FREE)` | `vm_map.c:16753` `VM_SYNC_KILLPAGES`：只有 `ref_count==1` 且無 shadow 的物件才 kill（`vm_map.c:21357`）；共享 vnode 物件通常什麼都不做 | — | 不用於檔案頁 |
| `madvise(MADV_FREE_REUSABLE)` | 匿名記憶體標為可重用，離開 footprint | 匿名、擁有者確定內容不要 | 只給 owner 的 CPU 端匿名暫存用；不在 Reclaim 外部路徑 |
| `msync(MS_KILLPAGES)` | 與 MADV_FREE 同路徑（`kern_mman.c:1067`） | 同上 | 不用 |
| `fcntl(F_NOCACHE)` | `kern_descrip.c:3600`：設在**該次 open 的 fileglob**（`FNOCACHE`），之後經這個 fd 的 read/write 不留快取；**不清既有頁、不影響 mmap** | 複製、下載、校驗大型模型檔時 | 預防：模型取得／搬移／SHA 校驗工具應用 F_NOCACHE，避免「複製來源頁」（R1 的 HYPOTHESIS）汙染快取。不是回收手段 |
| Metal `MTLResidencySet` `removeAllocation`＋`commit`／`endResidency` | 讓那些配置不再被要求常駐；頁可被 unwire、可分頁 | 擁有者確定 GPU 不再用（fence 完成） | 只改**分類**（wired→可分頁），不改實體佔用。不能當回收成功 |
| Metal `setPurgeableState:` `MTLPurgeableStateEmpty` | 丟掉 buffer 內容，實體頁還給系統（Apple 文件：Empty 立即丟棄；Volatile 讓系統在壓力下丟） | 內容可丟（scratch、退場的 P1 bank），且 GPU 不在用（fence 完成）、不在任何進行中的 command buffer | P1 退場 bank、vision staging 的**真實釋放**候選。NOT_VERIFIED：在 residency set 內、或 `MTLStorageModePrivate` 時是否立即反映在 free（E-W3） |
| 釋放 MTLBuffer（所有強參照清掉） | 驅動回收實體頁 | 同上 | P1 bank `Retiring→Free` 的正規路徑；P1 static 已能數到所有參照（`NativeAllocationProof.all_refs_clear`） |
| 程序正常結束 | 匿名全還；檔案頁變成無人映射的快取 | 只限明確閒置、受保護名單外、使用者允許的程序 | **R2 不擴大**。現有 idle-AI 固定設定檔路徑原樣保留，不加任意 PID 終止 |
| `purge`、`sysctl` 寫入、重啟 | 全系統 | — | 不做 |

## 3. 決策表：一頁到底能不能還

| 擁有者 | 頁狀態 | 之後有人讀？ | 處置 |
|---|---|---|---|
| manifest `ACTIVE`／`ACTIVE_CLOSED` | 任何 | 是 | **不動**（現役權重） |
| manifest `IDLE` 並宣告 `releasable` 範圍 | 乾淨、未被 no-copy 涵蓋、非 wired | 擁有者說否 | owner 自己 `MS_INVALIDATE`（Reclaim 送「請放」訊號，不代為動手） |
| manifest 的 GPU 配置 `RETIRING` | — | 否（fence 完成） | owner 釋放 buffer 或 `purgeable Empty` |
| 無擁有者、無映射、無開啟（C 類） | 乾淨 | 不知道 | 外部 `MS_INVALIDATE`，逐窗口預算，最舊先 |
| 無擁有者 | 髒 | — | 不動（`DIRTY`） |
| 別的活程序映射或開啟 | 任何 | 是 | 不動 |
| 打不開（REGION_ONLY）、權限不足、系統 | 任何 | — | 不動，只計入覆蓋率 |
| 匿名、別的程序 | — | — | 不動（只報） |

「沒有安全目標」時回 `NO_SAFE_TARGET`、0 GiB、HTTP 200，這是正常結果，不是失敗。

## 4. 未驗證、必須由小豆量的機制問題

| 編號 | 問題 | 為何重要 |
|---|---|---|
| E-W1 | 8080 閒置多久後，兩分片的 mincore 駐留仍在、但 vm_stat 從 Wired 回到 File-backed？ | 決定 QUIESCENT 的判定秒數 |
| E-W2 | `ri_wired_size` 是否包含 IOGPU 為 residency set／no-copy 釘住的頁？ | 決定能否用每程序 wired 拆分宿主 Wired |
| E-W3 | `setPurgeableState:Empty` 對 residency set 內、Private／Shared buffer，free 是否立即增加？ | P1 退場能否真正還 RAM |
| E-W4 | 對 no-copy 涵蓋範圍以外、同一檔的其他頁做 MS_INVALIDATE，是否影響 GPU 讀到的資料（S2 已用 72 位置金樣證明位元相同；再加 4 槽長跑） | S2 推廣到其他擁有者 |
| E-W5 | census 本身（開 900＋檔、mincore）前後，對照檔駐留與 free 是否不變 | census 是否真的唯讀 |
