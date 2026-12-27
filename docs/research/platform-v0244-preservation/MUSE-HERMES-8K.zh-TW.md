# 正式 Muse 後續短驗收（主控回報）

同一正式 native binary SHA256 e3c743fe06c9de34fea86d4c639826a61b0f4098cc3055831c9c127f7b21c6c0；來源為主控實測摘要，非此分支自行重跑。

- Hermes CLI safe-mode one-shot：明確選 Muse 8080，exit 0、323 正確；無設定或 Gateway 修改。
- 8K retrieval 原始真值精確。prompt 8078 tokens、cached 0；native prompt_ms 14267.7，約566.17 tok/s；TTFT 22.664s。測試期間出現另一個實際活躍槽，故沒有宣稱無競爭冷機效能；負載下 decode 8.3 tok/s。Swapout 未增加。
- 不代表 256K 滿上下文、四槽滿載、H3 共存或長時間穩定性通過。

保留數字，不含原始提示、回覆、環境憑證、路徑或設定。
