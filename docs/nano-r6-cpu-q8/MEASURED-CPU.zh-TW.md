# Nano 原生 CPU Vision BF16／Q8_0：隔離真實編碼研究收據
**裁決：mmproj-only CPU 實片編碼 6/6 PASS；正式端到端 Vision 品質、首 token logits、負載公平、四文字槽與影像同時工作均 NOT_VERIFIED。** 不部署、不合 main。本收據補足先前只測 header 的 README；其歷史紀錄保留，不應視為最新驗收。

源碼：本機確切 fc7a007ca92ac1f903ad2a28fe6a0e977f76b7e0（tree 820d4f320f96cf227d791aeb08c6e6dc5c8034a1），由 62ed8d9a563c168354130804dbcaf853738d8527（原完整 Vision A/B）增量整合 74ba3c3033f3fa04e74d339e0aca577bd30397b3、561ac743068b58097c25b4b85e65ee105b800d8d、8aae0f6cc01dc38bf7ba420758ba82f58b87ccca 及 fc7a007ca。完整 source tree 依本機 Git tree 核對。
- 2026-12-24 Mac M5 Max 128GB 原生 Accelerate，四 worker 各自有界 SGEMM。獨立 CPU bench binary SHA256 18642c46f3361920ad3d67d858802e8e58e88b7d9bbfc83d8e8828174a641f61；完整 host linked binary SHA256 c72bf4d345c4447aac1de5a2ff2bb2411f9fc3311863b5d04497c291ca51d229；既有官方 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。host link PASS 非 GPU 或正式服務驗收。
- 原始 BF16 GGUF 3,375,478,720 bytes SHA256 89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd，保持原檔。由獨立代理建立 Q8_0 GGUF 1,827,190,720 bytes SHA256 18199f6884e5f5856571d97efcdbb61d21d7cd12c6fa9e56a0fdb85f0f144571。獨立審查 65 F32 byte-exact，212 matrices canonical block32／34B，共51,609,600 blocks；權重相對 L2 .00570606。檔案減量 1,548,288,000 bytes，約1.442GiB，**不是**實體記憶體回收量。原始權重、衍生權重及 embeddings 都未提交 Git。
- 測試只讀三張合成圖 fixture（圖片 SHA 見 evidence/inputs.txt），各跑 BF16、Q8；可用相同 SHA 的素材重現。監測 51/51 次 production metrics running0, queued0, pressure1，Swapout 135268382 未變；strict free 26,896,318,464 至27,356,823,552 B，沒有中斷現役服務。CPU backend 原生回報 commands0、gpu_timestamps0，並未載入95B LM。
- 每案完整嵌入、geometry、有限值、BF16輸出長度已比對；完整原日誌（去除本機路徑與inode metadata）、分析 JSON、腳本、原輸出 SHA 錨點、採樣紀錄、manifest 置 evidence。原 embedding raw 留隔離本機；不混入私有圖片或模型。

| shape | patches | embeddings | BF16 s | Q8 s | BF16/Q8 embedding cosine | relative L2 |
|---|---:|---:|---:|---:|---:|---:|
|84×84|36|11|1.072616|1.406398|.9999141212|.01321284045|
|448×448|1024|271|5.469070|5.782939|.9992309527|.03923976767|
|560×700|2000|524|11.327267|11.671302|.9997277377|.02335802257|

Q8 CPU 比 BF16 慢0.334／0.314／0.344s。560×700 Q8 expand 890.446ms、GEMM 8297.499ms；BF16 expand 503.850ms、GEMM 8265.174ms。Q8 sampled phys_peak 25,199,144／194,151,072／381,109,064 bytes（BF16 25,215,528／194,626,208／379,257,648），接近原BF16，而不是檔案大小差額。不得以 memory footprint 推估整機可用容量。

CPU BF16 vs 歷史 MPS mode0 相同素材比較 cosine .9999999901／.9999999968／.9999999969，相對 L2 .000141018／.000079949／.000079252；仍非 bit exact，且原 L1 已證明 embedding 小差可放大至 LM logits 路由差，因此不得以高 cosine 推論 OCR 或完整 LLM 無損。完整 embedding SHA 與元素差異見 evidence/*.json。原 MPS 日誌另存 mode0；不宣稱相同負載下效能結論。

## 選擇器與獨立審查
既有 host A: `NC_VISION_BACKEND=cpu`、`NC_VISION_CPU_THREADS=1/2/4`，原 GPU 為預設；Q8 CPU only，拒絕 GPU Q8 和混用格式。Independent host A selector receipt 192 config: 12 accept/180 reject，測試收據 SHA256 9d645152b061ba0ac0a1d148510ca4164e95489b354d291582787e161274b52d。CPU完成、取消、pressure 各自獨立事件，不是假 GPU fence；同步返回才釋放工作資源，保留 rows 預算、終態及取消。A 仍保留一個 CPU Vision 所屬文字槽；**未證明**四個文字推理 + 一個影像同時進行，outside-slot B 是獨立研究，並未整合。原 4×256K/KV/DMTP 不能由單獨 mmproj 測試認定已防退化。

## 重現及後續
macOS15+ 現有 clang/GCD/Accelerate，不下載軟件或模型，沿 README host build，使用 SHA pinned 官方 metallib。獨立 benchmark `bench-nc-pixtral-cpu --execute MMPROJ IMAGE NEW.bf16 4`；需現役無請求、實機 pressure1、swapout 不增的批准窗口；60秒小中圖/120秒560×700監控，到限只正常終止自己的 benchmark。任何異常立即停止。用 `node evidence/compare.mjs BF16_OUTPUT Q8_OUTPUT` 重算完整有限元素及差異；保留原始輸出。正式測試使用同模型／圖／prompt／seed 及完整 native RID、slot、position、raw BF16、logits、真值 OCR/QA 和全負載窗口。不同模式不得在同一個測試混用。big1024、真實複雜文檔、並行/取消/服務穩定、正式品質全為 NOT_VERIFIED。不得在候選未驗前啟用正式服務。

獨立 source reviewer 裁決：561ac743、fc7a007ca 的 CPU wrapper 無 Metal object，BLAS TLS 有界，canonical Q8/F32、finite、shape/tail 檢查合理；對隔離研究收據無阻塞，但仍有前既有 img_break 欄位 F32 finite→BF16 rounding overflow 的極值邊界未封閉（正常權重與本次六組輸出皆有限），須正式部署前獨立修補測試。未將此缺口或新修正混入已驗 binary。獨立覆核本次六組 actual CPU 收據 PASS；完整模型與端到端真值 gates 尚未驗。
