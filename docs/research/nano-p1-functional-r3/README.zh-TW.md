# Nano P1 R3 四槽共享 Prefill workspace：原生功能驗收候選

**裁決：P1_NATIVE_FUNCTIONAL_ONLY_PASS**。此結論只涵蓋本次 active P4a/P2/P1/P4b 同一個研究 binary 的隔離 native RID 文本測試。不是和現行正式 production 的逐 token 等價、不是整體速度驗收、不是正式部署許可。

## 版本與範圍

- 從已通過靜態配置驗收的 c49a82f917e6c8bcf24372b311c9747c4b1ffb4a 繼續，原 S1/S2、P1 static probe 及歷史保留。
- Exact active shortstop engine SHA256 c9d0b46d07f66f9bc42b64d4ec5eb9bb193036915f0b114476b1e5ff36859450；8 個相關 headers 按 byte 保留，其中 5 個已在 static 祖先的 headers 無變化。
- Native host OFF / ON 都 PASS；OFF binary 與原正式 658667589cd5c0782… 相同，ON 研究 binary dc92281d4ab0afdf…；10 個 malformed native CLI RC2。此候選仍需 explicit experimental build 及 dedicated isolated native entry，不是新的正式啟動方式。
- R3 short plan、driver、parser 原樣保留在 `harness/short/`。Plan 為固定 benign token corpus／synthetic token array boundary cases，不含使用者私人文件或實務 prompt 內容。只測固定 4×262144、Q4_0 KV、DMTP k1/history8、S1/S2。Vision 保留設定，不做圖片推理。未改原配置、模型、量化或權重。

## 實機功能證據

| arm | 完成請求 | 目標 STOP（0 Decode） | 同槽 replay | 實際 lease events | 最大登記／borrow banks | READY Metal GiB |
|---|---:|---:|---:|---:|---|---:|
| P4a | 55 | 5 | 4 | 382 | 4／4 | 68.560 |
| P2 | 59 | 6 | 4 | 414 | 4／2 | 62.441 |
| P1 | 59 | 6 | 4 | 414 | 4／1 | 59.382 |
| P4b | 55 | 5 | 4 | 382 | 4／4 | 68.560 |

共 228 真實 native RID 請求、22 scoped STOP、16 same-slot replay；比較器核對 active P4 之正常確定性且無跨 RID/cancel 污染、私有 T16/borrowed bank、狀態／完成 fence、正確 release、取消／回復及 quiescence。DMTP 本次有實際 drafted/accepted 收據，並不降低或取消 DMTP。逐 arm native allocation receipt 完整的 8 GiB+2 GiB reserve、85 GiB admission 維持。

相對於 active P4 ready configured Metal bytes：P2 少 **6.118958 GiB**、P1 少 **9.178436 GiB**。這是 native Metal allocated/configured capacity 的實測，不是等量實體 RAM 釋放。前後 P4 數字相同；不把 file-backed/wired/anonymous 和 Metal allocation 相加。實際 OS sample 與 footprint 另列。

## 原服務恢復與記憶體觀察

在 bounded maintenance 內完成四 arm 並實際恢復原 production，READY/identity 證據確認。取樣 pressure 1、Swapout 增量 0，未超過 nominal 1000 秒授權窗口。Recovery start 約 112.09 秒，恢復 READY/identity 約 15.46 秒；這是本輪數據，非效能目標或一般恢復保證。

| OS 類別 GiB | 原 production before | 恢復當下 | 恢復後另次 parent 實際觀測 |
|---|---:|---:|---:|
| Free | 17.5487 | 17.0616 | 17.37 |
| File-backed | 61.1456 | 15.5825 | 61.27 |
| Wired | 4.7563 | 69.4939 | 4.75 |
| Anonymous | 38.2977 | 19.6105 | 38.36 |

恢復瞬間的 Metal/OS 類別出現暫態重新分類；後續獨立 OS 觀察回穩，沒有把分類轉移或 lazy page 變化當成實體回收量。後續親自觀測的 page counts 數據保留在 sanitized JSON 並標明沒有另存 raw artifact，不能從其製造 hash。正式原服務恢復後 HTTP 200 只是健康確認，不表示正式 P1 功能部署或完整正式服務推理驗收。

## 證據與防退化

`actual-functional-sanitized.json` 是實測聚合、確切 source/binary/harness pin、raw evidence SHA256 清單，不包括 PID、inode、私有路徑、raw prompt、profile、授權、逐事件／root 日誌；原始私有收據留於原本機證據環境。這次交付沒有重新執行 native 實機測試。Raw hashes 不可替代實際本機獨立驗收。

`native-source/` 保存較早 source-only 階段的精確說明與 CPU 測試，該階段標記 NOT_VERIFIED 不被覆寫。本輪實機裁決另見上方，兩種證據不混為一談。2167/2167 CPU contract PASS 屬 synthetic source-only；新複驗 `harness/test-validator-short.py` 只保留原 R3 synthetic 測試的 short loop（不改驗收條件）。重新跑一次 short synthetic 陽性與 20 個 deliberate mutations 全拒絕，輸出在 `harness/offline-tests-short.txt`。Synthetic PASS 絕非新增 native 實測。此 fixture 僅可在隔離目錄執行，會產生新 synthetic 文件；driver 本身不能直接啟動 native/HTTP/remote service。

## 未封閉項目

- 原 production 數值及完整功能防退化：NOT_VERIFIED（本輪相對於 active P4）。
- TTFT P95／吞吐全矩陣：NOT_VERIFIED，short gate 不具完整效能統計。
- 真實物理 RAM reclaim、重新分類／lazy 頁、長時間常駐：NOT_VERIFIED。
- 動態 Director bank 借還、Vision、H3、四槽近滿 256K、正式 HTTP 真實推理、跨硬體：NOT_VERIFIED。
- 不部署、不切換正式 CLI，不推 main；本候選單獨供 reviewer 與日後原生驗收。
