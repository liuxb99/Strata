# Nano R2 B4：A2 + B3 + Monitor 完整候選

合併父端 4f9bfb78e（正式 R2 A2 Vision + Monitor）與 4e9476348（B1/B2/B3）。單一 IQ3 owner、獨立 4 個原生 Engine 執行槽與各自 KV/GDP/MTP/scratch/context/queue；保留原 A2 Pixtral GGUF 來源為單一共用唯讀 NcPixtralSource，A2 每請求 embedding rows、獨立槽 Sa 和圖像後清除該槽 cache；原文字 greedy DMTP5 邏輯獨立不移除。圖片仍和 A2 相同採 plain decode（不假稱圖片請求的 DMTP5）。保留 Monitor/Reclaim 原正式路徑及能力資料：INFO model_loads=1 device_row_batch=0 slots=N images=1 vision_leases=1 blocks/vocab/chunk/experts/mtp；READY 實際分配完成並經各槽 calibration + memory gate 後發出，managed 明確要求四槽且拒絕默降單槽。

Vision staging 不允許同時多份: 整個 image prefill/encoder 以全進程單 lease try-lock 保護；另一個圖片請求明確拒絕而不是偷排隊或釋放其他 slot；圖像 embedding 消耗完後釋放 lease，其他 text/decode 不拿此 lock。啟動 cap = current device + 所有其他 slots + owner lazy + 固定8GiB reserve + 一次設定的 vision_budget。各槽啟動完再次量實際配置+ reserve；不足則不 READY，正常 QUIT worker。每一圖片 admission 讀當下 native recommended/explicit cap/有效工作集和 actual Metal bytes，保留8GiB與整份 vision staging；讀 kern.memorystatus_vm_pressure_level 必須等於1，讀不到/非1均只拒此圖像請求。編碼每個可中止點重查實際容量/壓力。禁止釋放別槽資源。OS free不是唯一門檻；整機壓力與Swapout仍需正式外部守護。四個「配置256K」非同時近滿真輸入。

## 配方（root 獨佔實機）
在已驗證 R2 profile 原 args 增加 `--serve-slots 4 --slot-cap-gib 85`，保留原始 `--ctx 262144 --mmproj ... --vision-budget-mib 2048 --spec-pack ...`、對應原官方 metallib、`NC_REPACK=0`、原 `--draft-k`、原有 Monitor 保護，不新增 model process。可選臨時 `NC_RID_GPU_TRACE=1`，每 RID 最多256個已完成 native command buffer fence，分 phase=prefill/decode_plain/decode_dmtp/decode_sampled、GPUStart/End、host觀察時間和status；關閉時不記錄。真正 GPU 同時運算以不同 RID 的有效 timestamp interval 交集證明；零/無效 timestamp皆不可宣稱 GPU overlap。不是 device row batch。

## 驗收狀態
- B2 舊 binary 短序列 2×32K、4×32/64/128/256K 原生 GPU 真 overlap PASS；原證據見 NATIVE-B2-ACCEPTANCE.zh-TW.md 及 checksum index（私有 raw logs/prompt未納 repo）。
- B4 A2 + B3 + Monitor host O2 arm64 link PASS，binary SHA256 `95259d6dd28a531cf3d99c90030c173eba524960f7fef5e6b18213acdd9120c6`，仍未執行；原 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。
- CPU native RID fixture PASS：4槽亂序/隔離、stale STOP/replay、text/圖片文法、共享 staging lease busy後可重入。管理 CPU line-protocol fixture PASS：4 RID並發、各自結果/DONE、取消恢復、images capability及image key。原 DSV41 HTTP fixture被sandbox本地port bind權限阻擋，不當成功；未啟任何模型，只使用既有管理測試依賴。原A2圖片真機結果見 vision-a2.md。
- 完整 B4 真機 FAIL/PARTIAL/NOT_VERIFIED 需以 root 独占驗收：單模型、四槽READY、原生capacity、4 同時長短真text decode overlap & completed RID timestamps、逐token同各自單路，mixed short greedy1與長 sampled seed parity（上游73cf2df的防退化canary，不宣稱Nano曾有同bug）；DMTP5每slot實際 offered/accepted、取消/錯誤後再用、單圖+三text同時、image後text identity/cache、兩vision安全拒絕/恢復、Monitor/Reclaim原功能。四者近滿262144實際長輸入另測；不以 short configured context冒稱。若cap壓力/超界/視覺失敗即回滾原R2並保存證據，不用第二個模型、不砍Vision、不默降context、DMTP或slots。
