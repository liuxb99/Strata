# 04 實測矩陣（交小豆在 Mac Studio M5 Max 128GB 執行）

R0 未在 Mac 上量任何東西。以下是 R1 起每一輪都用的同一套矩陣與口徑。

## 前提與安全

- 只能在使用者核准的 8080 維護時段內做（U-MM-1）；現役 8080、Director、RDC、Parsec、Tailscale、Hermes Gateway、ChatGPT 與其子程序不得停止。
- 同一時間只載一份 Nano；候選與現役不同時載入。
- 每格之前：pressure=1、Swapout 計數不增、GPU wired 已從上一格下降並穩定（已知會暫留約 2 分鐘）。
- 任一格出現 pressure≠1、Swapout 增加、context 降階、command buffer 錯誤或 token 不一致：記為 FAIL/PARTIAL，不重試掩蓋。

## 矩陣

槽數 × 每槽**實際**上下文 token（不是設定值；設定一律 `--ctx 262144`）：

| | 空閒（READY 後無請求） | 32K | 128K | 256K（近滿，≥250K） |
|---|---|---|---|---|
| 1 槽 | M1-0 | M1-32 | M1-128 | M1-256 |
| 2 槽 | M2-0 | M2-32 | M2-128 | M2-256 |
| 4 槽 | M4-0 | M4-32 | M4-128 | M4-256 |

每格跑兩個版本：**A0** a113f4a7（FP16）與 **A1** 現役 Q4（a67d38fc），之後各 R 候選再加一欄。4×256K 近滿需要四次約 3 分鐘以上的長 prefill，排在最後。

## 每格要記錄的欄位（口徑見 02-E，不可相加的欄位分開放）

| 欄位 | 來源 | 用途 |
|---|---|---|
| device allocated | 引擎 `currentAllocatedSize`（READY 與每格結束） | 對帳本 |
| 原生 MEM 帳本（R1 起） | 引擎 `MEM` 行 | 逐 buffer 對帳，需與 device 差 <1 MiB |
| phys_footprint、峰值 | `footprint -p PID` 或 task_vm_info | 程序實際匿名/私有 |
| GGUF、DMTP 映射區 resident / dirty / swapped | `vmmap -summary PID` 與區段明細 | **H1 判定**：dirty≈檔案大小 = COW 成立 |
| 系統 Wired / Anonymous / File-backed / Compressed / Free / strict free | vm_stat、既有 Monitor 帳本 | 全機 |
| Swapouts 增量、pressure | sysctl | 安全 |
| decode tok/s：單槽、4 槽各自與合計 | 引擎 DONE 行 | 速度門檻 |
| prefill tok/s、TTFT | PP 行 | P1 的代價 |
| DMTP 接受率 | DONE 行 | 不得退化 |
| 輸出一致性 | 同 prompt tokens、greedy 64 token 逐字比對 | 無損證明 |

## 速度門檻（不得退化）

- 單槽 DMTP5 k1 decode：**>100 tok/s**（R1 既有紀錄 119.82 tok/s，32 token prompt、262144 ctx）。候選與同日 A0 比較，差距 >2% 要說明。
- 4 槽同時 decode 的合計 tok/s 不低於同日 A0。
- prefill：P1 只允許「多槽同時 prefill 排隊」這一種變慢；單槽 prefill tok/s 不得低於 A0。

## 品質（只用在 Q 系列）

- 長上下文 needle：32K / 128K / 256K，每槽獨立內容。
- 同一長 prompt 的 FP16 vs 量化：top-1 一致率、KLD（上游 CONTRIBUTING 要求 Golden-36 KLD/top-1）。
- 多輪對話與工具呼叫抽樣；影像後文字。

## H3 共存（R5）

H3 門檻 strict free 36.22 GiB。在 Nano 4 槽 READY（空閒與 4×32K 各一次）時記錄 strict free，判斷 H3 能否在不 Reclaim、不 Swap 的情況下啟動；實際跑 H3 一段固定短片，前中後記錄全部欄位。
