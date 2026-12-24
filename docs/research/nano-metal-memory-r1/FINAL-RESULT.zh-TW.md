# R1 正式實機部署與完整隔離 A/B 證據（2026-12-24 17:50 台北）

R1 確認修復 Nano Metal 的**原始權重 COW 實體副本**，不是減配 Metal 或清除檔案快取。R0 原始碼根因回溯：官方Nano Metal首版 commit [`d270f65ac0aea625d53338427fdb431a3340a444`] 在 `nc_engine.mm` 第909/2692行引入主pack、drafter的 `mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE)`（fd本為O_RDONLY）。GPU NoCopy+residency使用其可寫映射，實機產生大量dirty頁。未找到要求權重整體可寫的正常讀取路徑或作者必須如此寫的明確說明；Qwen4引擎早已讀only/shared。修復同一載入位元組，僅切換mapping policy `NC_MAP_RO=1`；保留預設原路徑供獨立回滾，正式配置已明確設定旗標。

## 兩次獨立實機 A/B

第一次 Free 0.448→37.925 GiB，+37.478；第二次本機隔離port Free 0.935→38.441 GiB，+37.506。主模型和DMTP原檔 mincore駐留完全一致，映射 dirty 35.456+1.002→0 GiB；Metal配置皆59.076 GiB，四槽各262144 Q4 KV、DMTP5及Vision完全保留。第二輪隔離同一binary／metallib／控制器，未混入正常業務請求、沒有清除cache、未雙載。實際物理分區合計128 GiB。

| 指標 | A2 原版 | B2 shared RO |
|---|---:|---:|
| 1路 native decode 8題平均 tok/s | 107.725 | 107.6625 |
| 1路總吞吐 tok/s | 90.9526 | 90.2340 |
| 2路總吞吐 tok/s | 105.9349 | 105.4845 |
| 4路總吞吐 tok/s | 108.0269 | 107.6562 |
| 64 token固定單題 native tok/s | 96.2 | 96.1 |
| 4K（3916輸入）TTFT | 2.272s | 2.264s |
| 32K（32596輸入）TTFT | 20.515s | 20.474s |
| 128K（130906輸入）TTFT | 87.753s | 87.447s |

24/24 合成實務題逐字、token數與hash匹配（單、雙、四路各8題，cache=0），每種mode共接受584/1012 drafts；4/32/128K exact needle，A/B 15/15短文字、Vision、DMTP、32K內容相同。1／2／4總吞吐差<1%，128K首token略快，單路平均>100 tok/s（固定64短題不同 workload 未達100，據實列出）。冷啟指新程序啟動且OS快取自然保留，非冷磁碟。GPU utilization樣本、system fault計數見JSON，未能取得可靠GPU頻寬計數器，NOT_VERIFIED。System faults非單程序fault歸因。

## Swap來源與Qwen4

15:24切換後首批樣本系統已有約4.64 GiB swap；16:25 4719.62 MiB，135266986 pages swapout；16:42 4741.44 MiB，135268382（1396 pages≈21.81 MiB新增）。此後原Q4啟動、單槽近滿256K、R1兩輪A/B與Qwen嘗試均未新增Swapout，B2結束4733.44 MiB，屬先前留下的swap而非R1持續換頁，不能從總量推回每個頁面歸屬。未purge、未強制清除Swap，歷史原始系統頁擁有者不能可靠逐筆辨認。現役模型映射的kernel swapped_pages均為0。

Qwen4歷史映射主GGUF與MTP皆唯讀共享，dirty 0，即使舊77.9/80.1 GiB footprint亦同；沒有證據存在Nano式整份35 GiB COW副本。今日17:47新複驗啟動前原安全閘拒絕：raw free56.986 GiB，bounded credit24 GiB，conditional budget80.986 GiB，pressure1，swap4.622 GiB超過舊引擎限制≤2 GiB，native exit2，未載入Qwen模型。已安全恢復Nano R1；此輪Qwen新實測 NOT_VERIFIED，不繞過安全閘、不改正確已有映射。其他兼容/轉碼/arena可研究但不得視作確證權重副本，暫停R2–R5。

## 部署及剩餘Gate

已恢復現役8080並安裝正式持久LaunchAgent（已啟用唯讀共享R1，舊Q4及Qwen launch定義保留、停用自動啟動；沒有刪原版）。正式Monitor HTTP原生receipt驗證PASS：Metal allocation at READY 63432654848、main/dmtp mode shared-ro、虛擬映射單列、實體帳本守恆、未實機即時逐物件歸屬字段為null；隔離30/30測試PASS。防退化fixture與靜態反例見fixtures，仍需真模型回歸。

- 近滿256K原始Q4單槽歷史已PASS，R1此次32/128K實測PASS；R1新的單槽近滿256K及同時四槽近滿256K未完成，不冒稱。
- 真實業務使用中R1仍Free36.72 GiB、GPU利用率99%、兩權重dirty0，未持續swap。60分鐘長時間採樣已啟動，暫RUNNING；長期穩定性不得提早PASS。
- H3現役記憶體門檻一次實測Free37.35 GiB PASS，但Director工作台API授權尚未核實（HTTP401；不能視為實際准入）。暫NOT_VERIFIED；不得繞過Director執行、不停止任何受保護服務。
