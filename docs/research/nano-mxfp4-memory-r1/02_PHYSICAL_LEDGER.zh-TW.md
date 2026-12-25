# 02 物理記憶體帳本（無重複計帳）

數字由 `python3 mxfp4_mem_ledger.py --check` 產生（CHECK PASS）。單位 GiB。

## A. 口徑：哪些數字可以相加

| 量 | 來源 | 含什麼 | 不可與誰相加 |
|---|---|---|---|
| Metal READY（`currentAllocatedSize`） | 8080 log | 匿名 buffer 全長＋no-copy chunk 全長 | 任何實體量。它是**配置帳**，no-copy 的檔案頁也算 |
| 8080 phys_footprint | task_vm_info | 匿名＋壓縮＋IOAccelerator 私有 | 不含乾淨檔案頁，可與「8080 映射檔常駐」相加 |
| 8080 映射檔常駐 | mmap 區段 resident（mincore／vmmap） | 兩個 GGUF 分片＋DMTP 的在核頁 | 只算一次：no-copy chunk 與 trunk 來源頁落在同一個映射裡 |
| vm_stat File-backed | 系統 | **所有**檔案頁，含已無人映射的快取 | 與上一列重疊 |
| vm_stat Anonymous | 系統 | 所有程序的匿名頁 | 與 footprint 重疊 |
| wired | 系統 | 與上述各類重疊（XNU 把 throttled 算進 wired） | 不可相加 |

規則：**8080 實體佔用 = footprint + 8080 映射檔常駐**；系統其他部分 = vm_stat 總量減去這兩項。

## B. 增量閉合（IQ3 idle → MXFP4 idle）

| 項 | IQ3 | MXFP4 | 差 | 標記 |
|---|---:|---:|---:|---|
| Free | 36.69 | 0.83 | −35.86 | MEASURED |
| File-backed | 47.73 | 76.57 | +28.84 | MEASURED |
| Anonymous | 33.47 | 39.75 | +6.28 | MEASURED |
| Wired | 3.79 | 4.59 | +0.80 | MEASURED |
| 8080 footprint | 21.87 | 22.04 | +0.17 | MEASURED |
| READY | 59.08 | 70.91 | +11.83 | MEASURED |
| File＋Anon＋Wired 增量合計 | | | **+35.92** | DERIVED，與 −Free 殘差 −0.06 |

拆解（DERIVED，除註明者）：

| 去向 | GiB | 依據 |
|---|---:|---|
| 模型檔頁（8080） | +11.90 | 分片 49.716 − IQ3 檔 37.82；READY +11.83 吻合 |
| **非 8080 的檔案快取** | **+16.94** | File 增量 − 模型增量 |
| 8080 footprint | +0.17 | MEASURED |
| 其他程序匿名 | +6.11 | ESTIMATE：Anonymous − footprint；假設 footprint 近似 8080 在核匿名頁（footprint 也含壓縮頁，壓縮量未給；Swapout 無增量，影響應小） |
| wired | +0.80 | MEASURED，來源未拆 |

## C. MXFP4 idle 時誰持有什麼

| 持有者 | 類別 | GiB | 標記 |
|---|---|---:|---|
| 8080：專家 payload | 檔案頁（no-copy、駐留） | 44.625 | SOURCE |
| 8080：chunk 內夾帶的非專家位元組 | 檔案頁（no-copy、駐留） | 2.665 | DERIVED（47.290 − 44.625）|
| 8080：chunk 外的非專家位元組（含 header、tokenizer） | 檔案頁，load 時 memcpy 讀入，之後無人使用 | 0～2.426 | BOUND：取決於核心是否已收回 |
| 8080：DMTP pack | 檔案頁 | ≤1.002 | SOURCE |
| 8080：`sec1` trunk 複本 | 匿名（footprint 內） | 5.07 | MEASURED（load log）|
| 8080：4 槽 scratch/KV/DMTP ring/proxy 等 | 匿名（footprint 內） | 約 16.97 | DERIVED：footprint 22.04 − sec1 5.07 |
| **8080 合計** | | **70.33～72.76** | BOUND |
| 其他檔案快取 | 檔案頁，非 8080 映射 | 25.85～28.28 | BOUND（IQ3 時 8.91～11.34）|
| 其他程序匿名 | 匿名 | 約 17.71 | ESTIMATE（IQ3 時 11.60）|

之後的 idle 樣本：Free +6.45、File-backed −6.51 → 其他檔案快取下限降到 19.34。8080 的映射頁下限 48.29 被駐留機制持有，核心收回的是別人的快取（或 chunk 外 trunk 頁），不是 8080 在用的頁。

## D. 「約 17 GiB」的候選來源（全部 HYPOTHESIS，E0 判定）

| 候選 | 上限 | 支持點 | 反證方法 |
|---|---:|---|---|
| H-A 舊 IQ3 GGUF 的快取頁：8080 換模型後該檔不再被映射，但頁仍在 UBC | 37.82 | IQ3 時這些頁幾乎全常駐；換檔不會丟快取；核心只在需要時才慢慢收 | `fbr_census` 對該檔 `mincore`：resident 若接近 16.94 即成立 |
| H-B 取得 MXFP4 分片時的複製／下載來源（不同 inode）| 49.72 | 複製會把來源讀進快取；同 inode 的 SHA 校驗不會重複 | 普查找出與分片同大小、不同 inode 的檔；Downloads 等隱私資料夾普查不開，要另行確認 |
| H-C 其他工作（H3 輸出、log、影片）| — | 與換模型無因果 | 普查 top 檔案清單 |

「其他程序匿名 +6.11」的候選：

| 候選 | 支持點 | 反證方法 |
|---|---|---|
| H-D 系統 Metal 編譯服務（MTLCompilerService）：只有 MXFP4 在啟動時從原始碼編譯 336 KB MSL（01 §G）| 唯一的源碼層版本差異 | 8080 READY 後立刻與 10 分鐘後各量一次該程序 footprint |
| H-E 其他常駐程序在兩次量測間自然變動 | 兩次量測不是同一時刻 | 按程序列出 footprint，前後對照 |

## E. 預估與實測的界線

- **已實測**：上表 MEASURED 欄、private=0/dirty=0、Swapout 無增量、壓力正常。
- **源碼可證**：8080 沒有新增重複配置；trunk 是逐位元組複本；chunk 合併會夾帶非專家；載入後不再讀 trunk 來源頁；Reclaim 的普查範圍。
- **只是算術推得**：16.94 GiB 不屬於 8080 映射（在「8080 映射最多常駐整個檔」的上界下仍成立，所以這一點很穩）。
- **未證**：16.94 GiB 的具體檔案；6.11 GiB 的具體程序；no-copy 頁在 GPU 使用中能否被核心收回；footprint 是否等於配置（KV 按需歸零頁未觸碰的部分）。

## F. H3 共存推估（ESTIMATE）

H3 要求 strict free ≥ 2,373,718 × 16 KiB = **36.22 GiB**（`mac_memory_ledger.py`）。IQ3 時 36.69 剛好過。

| 情境 | 推估 Free | 與 36.22 差 |
|---|---:|---:|
| 外部快取與匿名回到 IQ3 水準（A） | 23.88 | −12.34 |
| A＋S1＋S2（下限 2.665／上限 5.091） | 26.55～28.97 | −9.68～−7.25 |
| A＋S1＋S2＋P1（P=1） | 35.61～38.04 | −0.61～+1.82 |
| **A＋S1＋S2＋P1（P=1）＋P4** | **36.32～38.75** | **+0.10～+2.53** |
| A＋S1＋S2(下限)＋P1（P=2）＋P4 | 33.30 | −2.92 |

前提：P1、P4 的實體節省等於配置節省（r0 帳本的 device 數字；footprint 22.04 與配置 22.77 只差 0.7，支持但不證明）。模型本身多出的 11.90 GiB 無法無損取回，所以 MXFP4 要與 H3 共存，P1 是必要條件。
