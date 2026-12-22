# R3-02：macOS 隱藏記憶體配置與 Metal 限額結論

標示：**SOURCE**＝讀原始碼（本 repo、mmh3、Director、Apple 開源 `system_cmds`）；**DOC**＝公開文件或社群實測；**NOT_VERIFIED**＝未在本 Mac 實測。本輪所有實機項目皆 NOT_VERIFIED（見 01 §0）。

## 1. 結論一覽

| # | 問題 | 結論 | 判定 |
|---|---|---|---|
| Q1 | 記憶體分布 | 口徑見 01 §2；數值待 `mac_mem_ledger.sh` | NOT_VERIFIED |
| Q2 | Metal 限額與帳 | `recommendedMaxWorkingSetSize` 是**每個程序**的建議上限，與「現在有多少實體空閒」無關；`currentAllocatedSize` 只看得到自己；Heap／Pool／in-flight 只能由各程序自己回報 | SOURCE＋DOC；數值 NOT_VERIFIED |
| Q3 | 無 UI 的 GPU 上限 | 有：IOGPU 的 wired 上限，sysctl `iogpu.wired_limit_mb`（macOS 14+；0＝系統預設，約 RAM 的 75%，128 GB 約 96 GB）；舊版鍵 `debug.iogpu.wired_limit` | DOC；本機值 NOT_VERIFIED |
| Q4 | `iogpu.wired_limit_mb` 是否適用 M5 Max／目前 macOS | 預期存在；只讀 `sysctl -a \| grep iogpu` 即可確認，**不修改** | NOT_VERIFIED |
| Q5 | 為何 File Cache 很多，H3 仍拿不到 | 見 §3：閘門只認 strict free；macOS 刻意讓 free 很少；而 file cache 主體很可能是 Strata 正在用、被 GPU wire 或會被立刻再讀的模型頁 | SOURCE＋推論；NOT_VERIFIED |
| Q6 | 36.22 GiB 與 Metal 真實可配置量 | 兩者是不同量：36.22 是「啟動前全機 strict free 下限」，由 `--vram-budget` 推出；Metal 可配置量是每程序 ~96 GiB 的建議上限。H3 真正受限於前者 | SOURCE |

## 2. 不可見的限額與它們的關係

1. **IOGPU wired limit（全機）**：GPU 正在使用的配置會被 wire；所有 GPU 使用者共用此上限。預設約 RAM 的 75%（DOC，ivanopcode devnote；Apple 論壇 thread 732035 也是同一說法，但 Apple 未公開文件化）。
2. **`recommendedMaxWorkingSetSize`（每程序）**：通常與上限同量級（約 96 GiB，NOT_VERIFIED）。它是建議值：Metal 超過它仍會配置，只是改成換頁（mmh3 `streaming.rs` 模組說明：「Metal does not refuse memory past the GPU's share: it pages」）。
3. **實體 free 頁**：macOS 的 pageout daemon 只維持 `vm.page_free_target` 左右的 free 頁，其餘都拿去當 file cache。這是設計，不是洩漏。
4. **Strata 的 wired 行為（SOURCE，Strata `engine/metal/src/mtl_rt.mm:49–58, 545–620`）**：Strata 以 `newBufferWithBytesNoCopy` 把 mmap 的模型檔直接包成 Metal buffer；GPU keep-alive 在最後一個 command buffer 後 120 秒內（預設 250 ms 一次）持續 `useResource` 所有 buffer，讓配置保持 wire；壓力等級高於 normal 才暫停。

**關於調高 `iogpu.wired_limit_mb`**：它只放寬「可被 wire 的上限」，不會產生任何實體 free 頁。H3 的 23 GiB 加上 Strata 遠低於 96 GiB，所以這個上限不是目前瓶頸（推論，NOT_VERIFIED）；調高反而讓更多頁可被 wire、更難回收。**結論：不建議修改，本輪也沒有修改。**

## 3. Q5：File Cache 很大，為什麼 H3 拿不到

| 原因 | 證據 | 判定 |
|---|---|---|
| A. 閘門刻意只認 strict free，不把 file cache 當可用 | Director `nativeVideoStrictFreePages` 只讀「Pages free」；mmh3 測試 `historical_low_raw_never_gets_cache_credit` | SOURCE |
| B. macOS 平常就把 free 壓低到 free target 附近 | XNU 設計；前輪 R21 自然流量 raw free 0.327–11.191 GiB | DOC＋前輪實測 |
| C. file cache 的主體很可能是 Strata 正在使用的模型頁：使用中被 wire，keep-alive 期間持續 wire；若被回收，Strata 下一次 token 會重新讀檔（R10b 實測 TE 0.3 s→15.3 s 這類退化） | Strata `mtl_rt.mm`；mmh3 `runtime.swift:98–101` 註解 | SOURCE；比例 NOT_VERIFIED |
| D. 回收 file cache 要靠系統在壓力下慢慢做；H3 若硬配，就是在製造壓力，動態 veto（壓力≠1、swapouts 增加、compressor >256 MiB）會先把 H3 停掉 | mmh3 `metal_pose_admission.rs:26–45` | SOURCE |

所以「理論可回收量」不能算進 H3 容量：可回收的一部分正是 Strata 的工作集。這也是使用者「不得將理論可回收量視為實際空閒」的原因。

**唯一不碰 Strata、又能直接增加 strict free 的方法**：讓不需要的程序正常結束。結束時其匿名頁與 Metal 配置立即變成 free；但它 mmap 的模型檔頁只會變成 inactive file cache，**不會**立即變成 strict free。因此釋放量必須用 strict free 的實測差值計算，不能用 footprint 預估（見 03）。

## 4. Q6：36.22 GiB 的組成

`mmh3 src/metal.rs:357–369`：

| 項目 | 值 |
|---|---|
| `--vram-budget` | 23 GiB（上限常數 `POSE_MAX_PROCESS_BUDGET_GIB`） |
| ControlNet checkpoint 再算一次 | 4,531,220,608 B＝4.220 GiB |
| pool | 1 GiB |
| 實體保護 | 8 GiB |
| 合計 | **36.220 GiB（38,890,958,976 B）** |

| `--vram-budget`（僅示意，不改） | 公式得到的 strict free 需求 |
|---|---|
| 23 | 36.22 |
| 16 | 29.22 |
| 14 | 27.22 |
| 12 | 25.22 |

與 Metal 的關係：H3 程序內的 `free_bytes()` = min(Metal 建議上限 − 自己已用, `--vram-budget` − 自己已用)（`crates/mmh3-metal/src/lib.rs:211–217`）。所以 H3 在**程序內**最多用到 23 GiB；36.22 是**程序外**要求全機先空出來的量。O1／O2 降低的是前者，不會讓後者自動變小；後者只會因 `--vram-budget` 改變而改變，而那是使用者的決定（見報告 D 清單）。

## 5. 新發現的口徑不一致（SOURCE，FAIL）

| 位置 | 讀法 | 是否含 speculative |
|---|---|---|
| mmh3 硬閘 `pose_resource_guard` → `physical_free_bytes()` → `runtime.swift:535` | `free_count × page` | **含**（給了 file cache 額度） |
| mmh3 動態 veto `vm_counters()` → `runtime.swift:859` | `(free_count − speculative_count) × page` | 不含 |
| Director `native_video_capacity.go` | `vm_stat` 的「Pages free」 | 不含（`system_cmds vm_stat.c`：`free_count − speculative_count`） |

同一個「strict free」有兩種算法。硬閘比 Director 與動態 veto 樂觀 speculative 的量（量級 NOT_VERIFIED）。這違反「不給 file cache 額度」的既有規則。修正見 05 的 G4-1（只會更嚴，不放寬任何門檻）。

## 6. Metal API 片段（唯讀）

`tools/metal_probe.swift`：印出 `recommendedMaxWorkingSetSize`、與 RAM 比例、本程序 `currentAllocatedSize`、`maxBufferLength`、`hasUnifiedMemory`、heap 尺寸對齊；不配置大 buffer、不送 GPU 工作。其他程序的 Metal 配置只能用：

```sh
ioreg -r -d 1 -w 0 -c IOAccelerator | tr ',' '\n' | grep -E '"(In use system memory|Alloc system memory|Device Utilization %)"'
footprint <PID>            # 看 IOAccelerator (graphics) 類別
sysctl -a | grep -E '^(iogpu|debug\.iogpu)\.'   # 只讀
```

`powermetrics --show-process-gpu` 能看每程序 GPU 時間，但需要 sudo，由使用者決定是否執行。
