# 03 方案評估與排序

基準：a113f4a7，4×256K，FP16 KV，device 64.83 GiB。節省數字以 `nano_mem_ledger.py --plan` 計算（device allocation）；實體佔用另註。全部是**靜態估計，未實機驗證**。

狀態欄：**官方**＝上游已有；**可直接啟用**＝現有參數即可；**本地已有**＝本 fork 已實作；**未實作**。

## 一、不損精度、不降 decode 速度（優先）

| # | 方案 | 狀態 | 4 槽預估節省 | decode 速度 | prefill / TTFT | 精度風險 | 難度 |
|---|---|---|---|---|---|---|---|
| **P1** | **Prefill 工作區租借池**：每槽只留 T≤16 的 decode 暫存；T>8 的 forward、影像列、MPS 路徑向共用工作區取 lease（P=1 或 2 份） | 未實作 | **P=1：9.07 GiB；P=2：6.05 GiB**（device 與實體同步下降） | 不變（decode 用自己的小暫存、同一 kernel） | 多槽同時 prefill 會排隊；單一 prefill 不變，工作區可回到 TMAX 4096 反而更快 | 無（同 kernel、同 T、同數值） | 中：重新綁定約 70 個 handle，加 lease 與斷言 |
| **P2** | **映射改 `PROT_READ, MAP_SHARED`**，先以 R1 證實 H1 | 未實作 | device 0；**若 H1 成立，實體約 35–38 GiB 重複頁變一份** | 預期不變 | 不變 | 無 | 低（改兩行 + 驗證），但要和 Reclaim 一起測 |
| **P3** | **Trunk zero-copy**：NC_REPACK=0 時 trunk 直接指向 mmap（大多數已在專家 chunk 範圍內），只複製要重排的 GDP wk/wv/wbeta 與合成小張量（約 0.5 GiB） | 未實作 | 匿名約 **4.5 GiB**；device 約 3 GiB；並消除 chunk 內 trunk 的雙重映射 | 同 kernel 讀同位元組；需確認 32 B 對齊無效能差 | 不變 | 無（位元組相同） | 中：Tensor 要能指向不同 buffer |
| **P4** | **DMTP 回滾歷史 8→k_max+1**（k=1 時 2 個位置） | 未實作 | **0.71 GiB**（k≤3 用 4 位置則 0.47） | 不變 | 不變 | 無 | 低 |
| **P5** | **Paged KV，按實際 token 數配置**：KV 改為固定大小頁（例如 16K token）+ gpuAddress 頁表（與專家目錄同手法），寫到哪配到哪 | 未實作 | 滿 256K 時 0；**4 槽各 32K 時 FP16 8.75 / Q4 3.72 GiB**；空閒槽接近 0 | 多一次間接定址，需實測（目標 <1%） | 長 prefill 時多次配置 | 無 | 高：kv_write、attn、attn_part、indexer select 與 Q4 版都要改 |
| **P6** | **相同前綴 KV 共用 + Copy-on-write**（依賴 P5）：頁表指向唯讀共用頁，寫入時複製；GDP 狀態另存快照（~30 MiB） | 未實作（CUDA 有 checkpoint 可借鏡） | 前綴 tokens × 10 KiB ×（槽數−1），例：16K 共用前綴省 0.47 GiB（FP16） | 不變 | **TTFT 大幅下降**（不重算前綴） | 無（需 token 與影像簽章完全相同） | 高 |
| **P7** | **工作區內 Metal Heap 別名**：依 forward 內存活區間讓不同時存活的暫存共用記憶體 | 未實作 | 約 1.5 GiB（只省一份工作區，P1 之後才有意義） | 不變 | 需加 hazard 屏障，可能略慢 | 無 | 中高 |
| **P8** | **閒置槽縮回**：結束後留住上下文（KV 已用頁、GDP 狀態），放回 lease；與 P1+P5 合起來，閒置槽只剩已用 KV + ~0.1 GiB | 部分（lease 概念已有） | 合併計入 P1/P5 | 不變 | 不變 | 無 | 低（在 P1/P5 之後） |
| **P9** | proxy head 固定基底共用 | 未實作 | 約 0.05 GiB | 不變 | 不變 | 無 | 低，優先序最後 |

## 二、可能影響品質（在第一部分之後）

| # | 方案 | 狀態 | 4×256K KV | 相對 FP16 節省 | 精度風險 | 說明 |
|---|---|---|---:|---:|---|---|
| Q1 | Q4_0 K/V，indexer FP16 | **本地已有、已部署 8080** | 4.25 GiB | 5.75 GiB | 中：合成 cos 0.996；長文品質 NOT_VERIFIED | 使用者需求寫「先不損精度」，但此項已在任務開始前上線，見閘門 U-MM-4 |
| Q2 | K8V4（K 用 Q8_0、V 用 Q4_0） | 未實作（上游 CUDA 有 q8_0 格式） | 5.25 GiB | 4.75 GiB | 低至中：attention 分數主要受 K 影響 | Q4 品質不過時的折衷 |
| Q3 | Q8_0 K/V | 未實作（上游 CUDA 有） | 6.25 GiB | 3.75 GiB | 低 | 最保守的量化 |
| Q4 | indexer K 量化 | 未實作 | — | 1.0 GiB | **中高**：會改變 top-2048 選擇 | 不建議 |
| Q5 | P5 分頁後各頁可用不同精度（舊頁降精度） | 未實作 | 視內容 | 視內容 | 中，且難驗 | 不建議 R1–R5 做 |

## 三、可直接啟用但不建議

- `NC_TMAX=1024`：省約 4.9 GiB（4 槽），prefill 變慢，速度未量；P1 能省更多且不慢。
- `NC_MTP_HOT_EXPERTS=64`：改變草稿路由，省得少（DMTP 專家本來就 zero-copy）。

## 四、不採用

- **Expert Arena 動態容量 / 按需 wired**：Metal Nano 沒有獨立 Expert Arena；專家是 zero-copy 全部常駐。讓冷門專家不常駐，GPU 讀到時會出錯，只能靠路由遮罩避開，那會改輸出（精度損失）且 decode 掉速。超出本研究的限制。
- 縮 ctx、減槽、停 Vision/DMTP、放寬 8 GiB reserve 或 vision 預留：使用者明確禁止。

## 五、預估組合（device allocation）

| 組合 | 4×256K device | 相對 64.83 |
|---|---:|---:|
| 基準 FP16（a113f4a7） | 64.83 | — |
| 現役 Q4（a67d38fc） | 59.08 | −5.75 |
| FP16 + P1(P=1) + P4 | 約 55.1 | −9.8 |
| Q4 + P1 + P4 | 約 49.3 | −15.5 |
| Q4 + P1 + P4 + P3 | 約 46 | −18.8 |
| 再加 P5，4 槽實際各 32K | 約 43 | −22 |

P2 不改 device 數字，但若 H1 成立，對 H3 最有感：實體可用記憶體可能多出 30 GiB 以上（扣除目前靠 Reclaim 才釋出的部分）。

## 六、與 Director / Monitor / Reclaim 的整合

1. 原生帳本：引擎在 READY 前與每次 lease 變化時輸出 `MEM` 行（buffer 類別、bytes、slot、是否在 residency set），8080 `/metrics` 與 Monitor 直接顯示，Monitor 不再自己猜。
2. Director 給 H3 的准入看兩個數：Nano 已承諾（committed）與保證可成長上限（P5 後 KV 未配頁）。是否允許 H3 暫用「Nano 尚未配頁的 KV 容量」是政策，見 U-MM-2。
3. Reclaim：P2 之後 GGUF 頁成為 GPU 正在用的唯一副本，Reclaim 必須把 Nano 的 GGUF 與 DMTP 檔案列為「使用中」不回收。R1 要先證明 `msync(MS_INVALIDATE)` 對 wired 的共享映射頁不會丟或改壞，並在 Reclaim 的保護清單加上這兩個檔案。
4. GPU wired 暫留約 2 分鐘的已知現象，P1 的 lease 歸還也可能有，量測時要等穩定後再取值。
