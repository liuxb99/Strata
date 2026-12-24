# Nano GPU softmax 完整模型 A/B：凍結客觀證據（PARTIAL）

## 實測範圍

2026-12-24 Mac Studio 128 GiB，使用同一原生 0.1.93 host binary `0c1f19f3e48edb78211141cdf217bd3f626e63dd16154fd704c1bb560813bd1c`，source `5e3827b7b56f4fc22cd4bdd93348951498fb7850`，同官方 metallib `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`。IQ3 source SHA256 `2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c`，mmproj `89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd`，4×262144 Q4_0、共享唯讀權重；temperature=0, seed=43，固定圖像與 prompt 雜湊，同一個測試實例依序替換 CPU mode0 / GPU mode1，不雙載，維護結束恢復原 R1（12:12:55Z）。Swapout 135268382 前後一致。無快取清除、無重啟其他常駐程序、無修改正式配置。

## 品質與零文字負載速度

在七個有完整兩邊回答、GPU fence、前綴及真值收據的圖表案例，逐字輸出 SHA 7/7 相同，OCR exact 58/60、QA 22/28；這是同七張已核驗證據的結果，不是全部 OCR 正確、或普遍數學無損。第八張掃描風格合成圖兩模式同樣因既有 2 GiB staging budget HTTP400 拒絕，NOT_VERIFIED，不降低解像度、不放寬門檻。真實多人及真掃描工程圖泛化仍 NV。

| 測資 | CPU encoder s | GPU encoder s |
|---|---:|---:|
| 1024 高清發票 |45.576|13.564|
| CODE4217 |9.595|5.424|
| 色形/文字 |6.297|3.993|
| 細字及數字 |78.305|18.655|
| 工程標註 |86.023|19.662|
| 表格 |69.226|17.247|
| 繁中混合 |77.065|18.625|

首個 image-conditioned next-token FP32 logits 已各 262144 個獨立記錄（既有 prefill fence 後，same position/cache=0，未覆寫）。Top1 7/7 一致，cos 0.965993–0.997562，相對 L2 7.1459%–27.3888%，最大 abs 4.91935（工程標註）。遠大於 mmproj-only BF16 embedding 誤差，不能只歸因於浮點末位，不預設 CPU 必然是數學真值。未完成同模式跨程序重複、固定 BF16 embedding replay、逐層 attn/logit 與 expert route 根因驗證。**數值無退化不通過宣稱，保持 GPU 選項預設關閉，未正式部署。**

## 排程驗收

560×700 零文字負載原生 encoder 10.288→5.767 s（1.784×），同樣 HTTP 11.289→6.772 s。GPU 1 路有效 decode 全窗 6.044 s（376 個命令相交），CPU 1 路、CPU/GPU 2 路及 GPU 3 路沒有完整覆蓋，因此不可直接宣稱同條件提速。GPU 2 路 55.298 s、3 路 80.561 s 只是實際觀測的存在競爭窗口（文字先結束），不得當作完整負載驗收；尚未排除原 114s 問題。原 CPU harness 用錯 decode phase（實際 decode_dmtp/plain），保留原始資料且 mode1 修正觀察判斷；由 GPU trace monotonic 開始/結束覆蓋裁決，不以 API 占槽替代。兩套 perf 都在 bounded deadline 停止，未完成全部 16 個條件。GPU 448×448 load0/load1 3.361/3.405 s 已有完整窗口，但無 CPU 對照。四槽近滿長穩、取消競爭、H3 共存仍未驗。

## 後續 L1–L6

基於完整模型品質相同、速度提升的實證凍結現有 A/B；重複同模式與 BF16 replay 釐清 logits 跨程序差異；融合與同步減少另選版本；將長文本負載循環覆蓋整段 encoder、逐槽公平及 GPU time/CPU wait 分開；T=1–4、dispatch X0、B2 真 backing、MoE group 溢位、256K indexer 與 TDSM 離線各自獨立研究。報表不帶裝置內部路徑/憑證；原始合成輸出、logits 及完整事件資料本機保存，摘要及證據雜湊見 `evidence/vision-full-model-ab-20261224/`。正式主線與服務仍未更版。
