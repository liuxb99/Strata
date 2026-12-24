# L3 Mac 真實 Vision 排程長視窗基線（2026-12-24）

source 70e8fc4ec1f48b73f982ad44ce3140f81e7ccf12，native binary SHA256 f5d03bcd98f88442a8e0a20beb4242d756b24f82be01a53a3e052983cfb9459f，官方 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。單張合成560×700，文字流要求16384 token；固定圖及 load 0/1/2/3，沒有 GPU 降解析度。mode0 是 GPU QK/PV 加 CPU softmax，**不是全 CPU Vision**；mode1 為 GPU softmax。原始 synthetic-only trace 的 SHA、去敏 strict 診斷及 safety JSON 在 evidence。原始 trace/私有路徑與請求內容不提交。

| Mode | text load | 判定 | encoder s | postcommit queue lower s | GPU span sum s | CPU wake sum s | CB count |
|---|---:|---|---:|---:|---:|---:|---:|
|0|0|PASS strict|10.387|1.595|1.117|1.202|20720|
|0|1|PASS strict|11.884|1.764|2.156|1.091|20720|
|0|2|PARTIAL: coverage invalid|231.003|220.200|2.143|1.382|20720|
|0|3|FAIL bounded timeout/no fence|NV|NV|NV|NV|NV|
|1|0|PASS strict|5.490|1.028|1.040|0.743|13040|
|1|1|PASS strict|6.272|0.630|1.906|0.700|13040|
|1|2|PASS strict|167.400|161.033|2.166|0.852|13040|
|1|3|FAIL bounded timeout/no fence|NV|NV|NV|NV|NV|

兩個 load3 都沒有匹配的原生 encoder fence，客戶端約241秒停止，不能把停止時間寫成完成延遲。mode0/load2 完成但兩文字 RID 之一早於 Vision fence 1.458s 結束，strict 拒絕；不能用兩個 load2 的差值作完整 GPU/CPU A/B。mode1/load2 的2條真 native text 視窗均完整包住 Vision；167.011s 有文字 GPU CB，雙 RID 重疊155.262s。Vision 在 postcommit span 內實測 queue lower161.033s、GPU2.166s、CPU wake0.852s，說明主要延遲是已提交後的排程等待，不是純算子時間。queue lower 是有界可觀測下限，非 GPU 驅動內部原因證明。根因證據不代表 fairness 候選有效。

各 timeout 採樣 pressure 1、Swapout 135268382 不變；這是 safety 通過，不代表功能通過。維護結束原 R1 復原 2026-12-24T12:51:37Z，四槽 Q4_0、Free 28.97GiB（運維確認）。新 fairness 候選本地 f5fdf2f6805f930fec3eb683f1722554cbc6c9aa 僅 host/CPU，未 GPU 驗收、不在本分支、不部署。用戶改優先全 CPU Vision 獨立研究，保留本基線及 fallback，不混成果。
