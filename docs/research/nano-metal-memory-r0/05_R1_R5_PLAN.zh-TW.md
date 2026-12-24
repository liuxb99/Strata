# 05 R1～R5 實作與驗收計畫

原則：每輪一個獨立研究分支、預設關閉的新旗標、預設路徑不變；先 host build 與 CPU 測試，再交小豆實機；不動 main、不 force push；8080 只在使用者核准時段切換，保留回滾。

## R1：量測工具 + 低風險無損（P4、P2 旗標）
- 實作：原生 `NC_MEM_LEDGER=1` 輸出每個 buffer 的名稱、bytes、群組、生命週期類別、slot、是否在 residency set；`/metrics` 帶出。`NC_DMTP_HIST=k+1`（預設 8 不變）。`NC_MAP_RO=1`：GGUF 與 DMTP 改 `PROT_READ, MAP_SHARED`。
- 實機：H1 判定（vmmap/footprint，A0 與 A1 各一次）；Reclaim plan 對 GGUF 分類；矩陣 M1-0、M4-0、M4-32。
- 驗收：帳本與 device 差 <1 MiB；`NC_DMTP_HIST=2` 與 8 在 greedy 64 token 逐字相同、接受率相同；`NC_MAP_RO=1` 逐字相同、decode 差 <2%、若 H1 成立則 GGUF 區 dirty 降到接近 0；Reclaim 不會回收使用中的 GGUF。
- 產出：H1 PASS/FAIL 結論與實際數字，決定 P2 是否進 R3 預設。

## R2：Prefill 工作區租借池（P1）
- 實作：每槽 decode 暫存 T_dec=16；`PrefillWorkspace` 持有 T=TMAX 的暫存、MPS lazy buffer、DMTP 與 T 相關 buffer；任何 T>T_dec、影像列、MPS 路徑必須持有 lease（斷言）；`NC_PREFILL_POOL=1|2`（預設關閉＝現行為）。
- 測試：**毒化測試**——每次 forward 後把「暫存類」buffer 填 NaN，若輸出仍逐字相同，證明分類正確；CPU lease 併發單元測試。
- 實機：M1/M4 × 0/32K/128K；4 槽同時送長 prompt（排隊）與 2 槽 prefill + 2 槽 decode 混合。
- 驗收：4 槽 device 比 A0 少 ≥8.5 GiB（P=1）；所有槽 greedy 逐字與 A0 相同；單槽 decode >100 tok/s；4 槽合計 decode 不低於 A0；單槽 prefill 不低於 A0；記錄排隊造成的 TTFT。

## R3：Trunk zero-copy（P3），P2 成立則一併設預設候選
- 實作：Tensor 帶 buffer handle；未重排的 trunk 指向既有專家 chunk 或新 NoCopy 包裝；只複製 GDP wk/wv/wbeta 與合成張量。
- 驗收：golden top-64 logits 與 A0 位元相同；匿名減約 4.5 GiB；decode/prefill 差 <2%；Reclaim 保護清單更新並實測。

## R4：Paged KV（P5）與成長准入
- 實作：固定頁（候選 16K token）、gpuAddress 頁表；FP16 與 Q4 兩種格式的 kv_write、attn、attn_part、indexer select；頁配置失敗的行為依 U-MM-2；Monitor/Director 顯示 committed 與保證上限。
- 驗收：4 槽各 32K/128K/256K needle 正確、與非分頁版逐字相同；4 槽近滿 256K 穩定；footprint 隨 token 成長、對話結束後依政策回收；decode 差 <1%。

## R5：KV 量化品質閘門 + 前綴共用 + H3 共存
- Q 系列：FP16 / Q8_0 / K8V4 / Q4_0 長上下文 top-1、KLD、needle、多輪與工具抽樣，決定 8080 長期用哪一種（U-MM-4）。
- P6 前綴共用（選做，依 R4 結果）；P7 Heap 別名（選做）。
- 24 小時浸泡；H3 共存（04 最後一節）。
- 交付：正式候選、部署與回滾步驟、與 A0/A1 同日對照的完整矩陣。

## 需要使用者決定的閘門

| 編號 | 問題 | 影響 |
|---|---|---|
| U-MM-1 | 是否核准小豆在維護時段切換 8080 做 R1 起的實機量測（每輪各自核准） | 沒有就無法實機驗證 |
| U-MM-2 | Paged KV 後，Nano 尚未配頁的 KV 容量能否借給 H3？若能，Nano 要成長時 H3 是否必須讓出（暫停/排隊）；若不能，P5 只省「實際佔用」不增加 H3 的保證空間 | 決定 R4 的准入設計 |
| U-MM-3 | Prefill 工作區要 1 份（省 9.07 GiB，同時 prefill 排隊）還是 2 份（省 6.05 GiB） | 省記憶體 vs TTFT |
| U-MM-4 | 需求寫「先不損精度」，但 Q4 KV 已於 08:58 上線。保留 Q4 直到 R5 品質閘門，還是先回 FP16 / 改 K8V4 | 精度風險 vs 5.75 GiB |
