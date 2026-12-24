# Nano R2 B4：Mac 128GiB 四槽正式部署實測
日期 2026-12-24，Mac Studio Apple M5 Max 128GiB。已取得使用者授權切換既有8080；其他常駐服務不動。現役原生來源 a113f4a70625ccef9f81fd5c21f26d1325167ded，binary SHA256 95259d6dd28a531cf3d99c90030c173eba524960f7fef5e6b18213acdd9120c6，官方原 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。獨立部署快照，不覆蓋原R2及Qwen4。

## 參數及根因
- 同既有 IQ3_XXS GGUF / BF16 mmproj / 官方 DMTP5，NC_REPACK=0；--ctx 262144 --serve-slots 4 --slot-cap-gib 85 --draft-k 1 --vision-budget-mib 2048。
- 第一次原 NC_TMAX=4096 在 load_mtp 後被 multi slot admission denied 正確拒絕，並完整恢復原R2。唯一有效配方變動使用現有原生 NC_TMAX=2048，run_serve 的 min(n-pos, TMAX) 控制 prefill 分段，不變更 ctx / KV/權重或安全 cap。
- 配置後 native_multi_admitted: slots=4, model_loads=1, device_before=50716393472, device_after=69605621760, cap=91268055040 bytes。DMTP 各槽校準後 actual=69606670336（64.83GiB），reserve_including_vision=10737418240, limit=91268055040, allowed=1。
- 第二次配置已READY，但測試請求的 repetition_penalty 官方不支援，HTTP400 正確拒絕，驗收腳本回滾；未修改模型或允許不支援參數。第三次使用合法temperature/top_p/seed，完整短流通過並保留候選。

## 實測
| Gate | 證據 | 結果 |
|---|---|---|
| 4槽256K API | /slots 4×262144，實際同時 processing=4，model_loads=1 | PASS |
| 逐RID隔離 | 4個不同請求連續與並行輸出逐字相同，token counts相同；包括1-token greedy及非greedy seeded，HTTP200×4 | PASS |
| 真GPU同時執行 | 4個 native RID 11–14，166有效 decode fence intervals，247 overlapping pairs，最大同時4 distinct RID | PASS |
| DMTP5 | 4個獨立長文字請求（64/61/64/64 output tokens），161 offered、88 accepted（54.66%）；各請求accepted 19/20/21/28，2.501s最慢完成 | PASS 短流 |
| Vision | 448圖271 embeddings，4.862秒編碼，5.502秒HTTP，正確house red/roof brown/door yellow/sun yellow，image後文字391正確 | PASS 基本圖像 |
| UI | 現役HTML含mon-mem-stack / mon-reclaim-run，128GiB ledger MEASURED守恆；無confirm Reclaim POST400 | PASS 安全接線，不宣稱新實際回收量 |
| Memory | 25次OS採樣，最低Free0.198GiB；pressure1，Swapout 135266986不變 | PASS 本次短流，安全容量非長期保證 |

此配置不以四份模型/排隊冒充多槽，也沒有宣稱 device fused row-batch。固定上下文容量與每槽同時實際填入近262144 token不同；四槽近滿256K、長時間穩定、同時高解析多圖、OCR精度/CUDA數值、與H3共存，皆NOT_VERIFIED。單純開啟DMTP的budget及接受率不可作長上下文性能結論。保留原 R2 rollback。

## 原始證據雜湊（本機保留）
- 84bb06c71f07b70cd549c75714500f0f2eace7cc65dc870bc6f82a042b7615d6  activation.log
- f1fa286c0e62e55076e5272cd9ecb5d944f296a9dfa4f78dd97a2568c763cbb0  http-text-test.log
- f576905b30a75e681ff7f6b3da2d43506b8d64ddfce1c44347bb96ae6157d3e5  http-vision-test.log
- 3383ee7b482d53c843a78ec6fa8139c93a6d14574ff3ff69435534dcd11e4031  http-dmtp-test.log
- 07cbf8422a7df294d97a6501ccbd4d7b3729c81330b582d1a14053092135ef85  http-native-overlap.json
- 0db4629c79038199af7ecd0f957ea35c465f65ecf675da91d38ee754acc3def8  activation-memory.log
- 77c8e9e49f2ab6e8e373a0dc6a3b1c997d7f9619ca781282492d199bac5935a5  candidate-slots.json
- fa16e5a77df4121e961ba9fea4549da60b47e41cebca8f060b9ffbb72dbc9ab3  candidate-models.json
- 467e5e87400607e5c071a72d116d071a70d550eb54876ffa1eda85dd0ec06b88  engine.stderr.log

測試腳本與GPU紀錄包含獨立原始回執，不將敏感本機路徑、完整服務日誌、權重或資料推Git。

## 正式啟動配置保全
- 16:27 已將同一成功配置以新專用LaunchAgent安裝至登入啟動，plist與運行快照逐位相同（SHA256 ecce3d74611c856467e7ab321c926ca3ef32b23f473b6712186e609903e15c46）。
- 僅停用早已停止的舊Qwen4自動登入啟動，原plist及完整版本保留；Nano新啟動項enabled，當前8080未重啟、四槽再次核對。尚未重開機驗證。
