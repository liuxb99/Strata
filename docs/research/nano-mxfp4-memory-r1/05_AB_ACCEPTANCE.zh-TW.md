# 05 單變數 A/B 驗收與停止線

## A. 固定條件（每一臂都一樣）

- 模型：同一對 MXFP4 分片（同 inode、同 SHA）；DMTP pack、mmproj 相同。
- 設定：4 槽 × 256K、Q4_0 KV、NC_TMAX=2048、DMTP5、CPU Q8 Vision、Monitor、Reclaim 啟用、`NC_MAP_RO=1`、`NC_REPACK=0`、MSL SHA 鎖定。
- 不重開機、不執行 purge／memory_pressure、不清全系統快取、不以重啟 8080 冒充回收。
- 一次只改一個變數；每一臂都用獨立 binary 或環境變數開關，基準臂 B0 = `232fbce47` 現況。
- 在研究用 port（不是現役 8080）上跑；需要 8080 停機的臂，由你指定時段。

## B. 量測口徑（避免歷史狀態干擾）

系統 Free／File-backed 受「之前讀過什麼檔」影響，不能直接比。主指標改用**與歷史無關**的 8080 自身量：

| 主指標 | 怎麼量 |
|---|---|
| READY | `native_multi_ready_gate actual=` |
| 8080 footprint | `footprint -p <pid>`（或 task_vm_info phys_footprint） |
| 8080 分片常駐 | S0 的 `weight-resident` 行（mincore，只讀） |
| chunk 數、chunk 跨度 | load log |
| 輸出一致 | 固定 prompt 集、greedy、單槽：token 序列完全相同；另以 `--golden-out` 比對 logits 位元相同 |
| 速度 | 單槽 decode tok/s（短輸出＋4K 輸出各 5 次）、單槽 prefill tok/s（8K）、load 時間 |
| 多槽 | 4 個請求同時（同 README 的 214 token smoke）＋DMTP 接受率＋Vision 812×476 |

次指標：每臂 READY 後 idle 10 分鐘，1 Hz vm_stat、Swapout、壓力等級；E0 普查前後各一次。

順序用 ABBA（B0、X、X、B0），兩次 B0 的主指標差當作雜訊帶。

## C. 實驗矩陣

| 臂 | 單一變數 | 預期（PASS 條件） | 停止線 |
|---|---|---|---|
| E0 | 無（唯讀普查） | 舊 IQ3 檔 resident、其他大檔、MTLCompilerService footprint 有數字；8080 映射頁 ≤ 50.72 GiB | 普查造成 8080 tok/s 掉 >1% 或任何 Swapout 增量 → 停（r5 曾發現走訪家目錄會回收 vnode，所以只掃指定資料夾） |
| E1 | R1 `protect.json` | 預覽候選含舊 IQ3 檔、不含任何 MXFP4 分片／DMTP／H3 熱檔；正式回收後 8080 主指標不變、strict free 增加 ≈ 該檔 resident | 候選清單出現 8080 映射的檔 → 立即停，不執行 |
| E2 | S0 量測行 | 輸出位元相同；footprint 變化 <16 MiB；log 出現兩分片的 resident 數字 | 任何輸出差異 |
| E3 | S1 `NC_EXACT_CHUNKS=1` | chunk 數 28～56；READY −2.665 GiB（±0.01）；輸出位元相同；decode tok/s 落在 B0 雜訊帶內（目標 ±1%）；load 時間 +5% 內 | 輸出差異；tok/s 低於雜訊帶；Residency Set 加入失敗 |
| E4 | S2 `NC_TRUNK_SRC_RELEASE=1`（在 E3 之上） | 分片 resident 降到約 44.63 GiB；30 分鐘負載後 trunk 範圍 resident 仍接近 0；輸出位元相同；tok/s 不變 | trunk 範圍 resident 回升 >100 MiB（代表有人在讀）；任何輸出差異；msync 錯誤 |
| E5 | S3 離線 metallib（僅 E0 證實 H-D） | 逐 kernel fixture exact、logits 位元相同；MTLCompilerService 在 READY 後無大額 footprint | 任何數值差異 |
| E6 | P1 lease（P=1） | READY −9.07（±0.05）；單槽 decode／prefill tok/s 不變；四槽同時 prefill 的 TTFT 在你給的上限內（U-MX4）；輸出位元相同 | 輸出差異；lease 斷言失敗；TTFT 超過上限 |
| E7 | P4 歷史 8→k+1 | READY −0.708（k=1）；DMTP 接受率不變 | 接受率下降或驗證回滾錯誤 |
| E8 | 全部合併（E3＋E4＋E6＋E7，E1 設定） | H3 准入：strict free ≥36.22 GiB 時 H3 啟動成功，8080 主指標不變 | 壓力 ≥2、Swapout 增量、任何 8080 請求失敗 |

Indexer Q4_0 不在矩陣內：它會改變數值，需你另外同意並另立長文檢索驗收。

## D. 全域停止線（任何一臂觸發即停、回到 B0）

1. 任一 greedy 輸出 token 不同，或 logits 位元不同。
2. 該臂期間 Swapout 有增量，或壓力等級 ≥2。
3. READY 准入失敗，或 8080 任何請求非 200。
4. decode tok/s 低於兩次 B0 的雜訊帶下緣。
5. Reclaim 候選中出現 8080 映射的檔、DMTP、mmproj 或 H3 熱檔。
6. 需要重開機、purge、memory_pressure 或重啟 8080 才能達成的「回收」，不算 PASS。

## E. 預估與實測要分開記錄

每一臂的收據都寫三欄：**預估**（本報告的數字與出處）、**實測**、**判定**（PASS／FAIL／NOT_VERIFIED）。預估與實測相差超過 10% 時，先修帳本模型再往下一臂。
