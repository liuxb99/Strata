# 05 四路並行、Queue／Residency、Keep-alive 與實體記憶體

## A. M1：四槽完全不合批（已確認：實測＋原始碼）

- `run_multi_rid`（`nc_engine.mm:4464`）：slot 0 是 weight owner 本身，slot 1～3 由 `make_execution_slot`（3569）建立，**每槽一個獨立 `MTLCommandQueue`（3585）與執行緒**，各自跑完整的 `run_serve_protocol`。INFO 行明示 `device_row_batch=0`（4534）。
- 因此四槽同時解碼時，每槽每 token 都各讀一次 4.58 GB 主幹＋0.69 GB 專家；GPU 只是在四個 queue 之間分時。
- 實測（`FINAL-RESULT` 第 11-14 行）：1 路 107.7、2 路 105.9、4 路 108.0 tok/s 總吞吐 —— 加槽不增加總吞吐，與「頻寬已滿、沒有共用讀取」一致。
- 跨槽合批（每步把各槽當前 row 疊成 T=2～4 一起跑主幹）在帳本上 T=4 只需 1.394 倍位元組，四路總吞吐模型上限約 2.5～2.8 倍（plain，未含 DMTP）。這需要：每列各自的 position、各自的 GDP 狀態（`nc_gdp_step` 以列索引選 state）、各自的 DSA KV 與 indexer、各自的 SEL；MoE dedup kernel 已支援 T≤4 多列。**架構變更、高成本**，且要先證明每列輸出不受同批其他列影響（上游 CUDA 宣稱 decode kernel「row-invariant」，`ncx_spec2.inc:5-7`，Metal 需自證）。列為 R5。

## B. M2：子槽 queue 沒有 residency set（原始碼確認，影響待實測）

- owner 在載入結尾 `[q addResidencySet:resset]`（917-920／1064-1067）；子槽的 `s.q`（3585）沒有加，`s.resset` 也是 nil，所以子槽自己 `nb()` 配的約 90 個 buffer 都不在任何 residency set 裡（1178）。
- 子槽每個 encoder 靠 `mark_sec4_used`（1271-1275）對所有專家 chunk 呼叫 `useResource`，以及每個 `setBuffer` 的隱式追蹤。
- 可能後果：子槽每次 commit 的駐留處理成本較高，slot 0 與 slot 1～3 的單請求速度可能不同。修正很小：子槽 queue 也 `addResidencySet:owner.resset`，再為子槽自己的 buffer 建一個 set。
- A/B：同一請求分別只送 slot 0 與只送 slot 3，比較 tok/s 與每個 CB 的 `GPUStartTime − commit 時刻`。

## C. M3：沒有 GPU keep-alive（原始碼確認；Qwen4 已有 M5 Max 實測）

- Qwen4 runtime 的註解（`engine/metal/src/mtl_rt.mm:79-89`，#6078）：約 1 秒沒有 command buffer，macOS 會放掉程序的 GPU 配置，下一個 CB 要等；M5 Max 上同一個 21-token 追問，間隔 ≤1 s 時 prompt 155 ms，間隔 2～4 s 時 440 ms。Qwen4 的解法是每 250 ms 送一個指名所有 buffer 的單執行緒 kernel，最多維持 120 秒，記憶體壓力高於 normal 時暫停。
- Nano 引擎完全沒有這個機制（`nc_engine.mm` 搜尋 keepalive 為 0）。工具呼叫之間常有數秒空檔的 agent 對話，每一輪都可能多付約 0.3 秒 TTFT。
- 與 H3 共存的取捨：keep-alive 期間配置保持 wired；因此要沿用 Qwen4 的「壓力升高即暫停」與短視窗設計。

## D. 同步與等待總表

見 `02_DECODE_LEDGER` E 節。重點：DMTP 回合、取樣 token、Vision tile 三條路徑都是「CPU 編完 → commit → 睡眠等待」，GPU 在 CPU 編碼與喚醒期間空轉；只有 plain greedy 有 pipeline。

## E. 實體記憶體帳本（沿用記憶體 R0／R1 的口徑，不重做）

| 項目 | 現況 | 可再省 | 方法 | 來源 |
|---|---|---|---|---|
| 主模型＋DMTP 權重 | 唯讀共享後 dirty 0（R1 已省 37.48 GiB） | — | 已完成 | `README.zh-TW.md`（R1） |
| 主幹匿名副本 | 5.07 GiB | 約 4.5 GiB | trunk 改 NoCopy（記憶體 R0 P3） | 記憶體 R0 |
| 每槽 prefill 暫存 | 4 × 約 3.15 GiB | 約 9.07 GiB | 四槽共用一份工作區（P1） | 記憶體 R0 |
| DMTP 回滾歷史 | 4 × 241.5 MiB | 約 0.71～0.94 GiB | 歷史 8→2 位置（P4）或改重算（S5） | 記憶體 R0／本文 04 |
| Vision 編碼 | host 匿名約 0.95 GB（1036²）＋ mmproj 3.3 GB 檔案快取 | 匿名峰值可歸 0 | 改 GPU 常駐並租用 P1 工作區；mmproj 唯讀映射 | 本文 01 |
| KV（Q4） | 4 × 256K 全長配置 | 0～3.72 GiB（短對話） | 分頁 KV（P5） | 記憶體 R0 |

- 與 H3 共存：Vision 改 GPU 常駐後，編碼期間的工作集從「host 0.95 GB＋大量小 MTLBuffer 反覆配置」變成「租用既有工作區」，可預先納入 Monitor 的准入數字；mmproj 的 3.3 GB 是乾淨檔案頁，Reclaim 可回收，不應計成 Nano 的常駐。
- 本輪沒有新的「整份權重重複」類發現；記憶體面最大的剩餘項仍是 P1（9.07 GiB）。
