# 正式 Nano CPU Vision Q8 完整模型客觀圖像品質收據（研究環境）
同一完整 host binary c72bf4d345c4447aac1de5a2ff2bb2411f9fc3311863b5d04497c291ca51d229，原權重 89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd 和衍生 Q8_0 18199f6884e5f5856571d97efcdbb61d21d7cd12c6fa9e56a0fdb85f0f144571；完整 Nano LM SHA256 2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c。不更改已測原碼、不宣稱 Q4 或 SIMD 已採用。原四路256K、Q4 KV、DMTP5研究環境，Vision CPU 4 threads。此為隔離維護候選，並非正式部署。
- CPU BF16 與 CPU Q8，同一 binary、同一 7 張合成／官方 fixture、同 prompt SHA、seed43，temperature0。原輸出字節 SHA逐案核對，raw 對話完全一致（7/7）；與原 MPS BF16 也 7/7 一致。獨立真值 OCR 58/60、QA 22/28，零 baseline 正確欄位遺失。這是「相對同一基線無客觀答覆退化」；**非**完全正確 OCR/QA 或全面無損。未歸類圖／scan-like 不算 PASS。
- 全 logits 比較 first image-prompt next-token 262144 FP32 finite，top1 七組均一致，但各案相對 L2 7.3703% 至23.8410%；不等於位元無損，工程圖 15.8250%。所有模型數值、序列、其他文件和素材不能由 7 個樣本外推。
- Native timing 各有效圖見下，CPU commands=0；模型語言部使用 Metal 並不表示 Vision CPU 仍用 GPU。各圖取相同原始尺寸／對齊後像素及 embeddings；獨立 reviewer 按 RID／slot／lease 連接 native phase。原始 raw text、去除本機路徑與 PID／request標識的 timing、必要 receipt、客觀 truth 逐欄與 logits 摘要收錄同目錄各 archive JSON，沒有原圖、權重或完整 logits payload。archive 各 file SHA256 是歸檔文字（不是重新計算原始私有Path日誌 SHA）；原 receipt 內 `timing_evidence_sha256` 為原未去敏文件的 SHA。raw 回答未修改，原 response_sha256 可重驗。
- archive 格式 `{"files":{"filename":{"sha256":"...","content":"UTF8 original or explicitly sanitized text"}}}`，可讀 JSON 重新輸出每檔；不是壓縮成果或模型。原圖與 raw logits留隔離環境。

| case | CPU BF16 encode s | CPU Q8 encode s | embeddings | Q8 vs BF16 first logits L2 | raw identical |
|---|---:|---:|---:|---:|---|
| official-big1024 |39.434|41.132|1405|17.1828%|yes|
| official-code4217 |11.641|12.105|509|7.3703%|yes|
| official-shapes |7.862|8.241|359|10.1297%|yes|
| synthetic-en-numbers-size |63.846|66.318|1959|23.8410%|yes|
| synthetic-engineering |68.917|71.914|2071|15.8250%|yes|
| synthetic-table |57.852|59.070|1835|17.8577%|yes|
| synthetic-zh-mixed |63.941|65.612|1960|16.3608%|yes|

CPU Q8 在本組隔離圖像 encode 用時均比 CPU BF16 多；選擇 Q8 目標是較小權重及與 GPU 文字共存，不能宣稱 CPU Q8 加速了孤立 Vision。

## 實際 0–3 文字競爭的 CPU Vision 共存
2026-12-24 隔離維護期間真 GPU 文字流競爭，同一 Q8 CPU 4worker、560×700 synthetic fixture。獨立 reviewer 對每一要求文字 RID 的 native Decode CB 完整包絡驗收：從 Vision encoder 開始前一直有請求及相應 native decode CB，到完成後才停止收集；非僅 HTTP active 數，也**不是**保證 GPU 各路無間隙連續運行。四案獨立退出碼 0；無早期 EOS、受控合成文字 abort 屬測試劇本；Vision 無 GPU commands，終態回應、lease釋放及排空正常。最高為 3 text +1 image，**不是**四個文字槽之外再開影像。實際原生 GPU CB 數及間隙見 load.audit.archive.json，完整 native trace 私有原檔只保留 SHA 及已去敏 Vision RID event，避免披露不必要細節。
| text streams | Q8 Vision encoder s | true text RID count | Q8 Vision GPU commands | max observed window gap |
|---:|---:|---:|---:|---:|
|0|12.228725|0|0|N/A|
|1|13.125846|1|0|1.308 ms|
|2|13.315221|2|0|15.812 ms|
|3|13.372269|3|0|30.372 ms|

Q8 七圖的698次記憶體採樣全部 pressure1、Swapout135268382 不變，min strict free17.75GiB。load0–3 全部排空，minFree 最低約19.48GiB，監控無中止。原服務於 2026-12-24T13:37:30Z（21:37:30 Taipei）恢復，root 維護結束退出0，pressure1、strict free23.459GiB、Swapout135268382 不變。沒有聲稱連續長期、多圖排隊或壓力情境全面通過；outside-slot B4、長時驗收、全數值 bit exact、其他業務真圖、極端 img_break rounding 邊界仍未封閉。
