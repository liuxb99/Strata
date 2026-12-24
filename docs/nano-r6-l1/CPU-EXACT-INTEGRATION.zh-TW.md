# R6 L1 CPU exact-row 1/2/4 worker 完整 A/B 基準移植

基於62ed8d9a5（凍結Vision真模型A/B證據），重用 b25916208347394cc87e2fadd383cb88e3e369dc 原生 CPU row helper 和 fixture，helper blob ccfd1d8b405ac4565a657f84c3c77e29b769e86a 完全不變；原 CPU189合成組及20,753,889 floats bitwise相同的證據保留（原branch，不冒稱本整合真模型通過）。此處只修改CPU分支：1/2/4 workers，未設定或1保留原本逐row literal及每行原樣 exp(float)/double順序/float除法。2/4為同步GCD bounded shards，原QK/PV兩fence維持；錯誤後不提交PV。現有GPU mode1原樣保留，CPU thread count >1 與GPU mode1互斥而拒絕，不能混測或fallback。原native Metal library、Vision budget、4槽、模型、Q4 KV、DMTP及服務均不動。

Host syntax-only實測exit0；本次主機沒有執行GPU、模型、正式服務或大建置。原合成CPU結果適用未變的helper，完整新合併路徑GPU/CPU端到端 NOT_VERIFIED。真正 bitwise 必須單一變數驗證，不能只比較輸出字符串或cosine。

## 實機驗收（總整合維護窗）
- 相同候選binary，NC_PIXTRAL_GPU_SOFTMAX=0，NC_PIXTRAL_CPU_SOFTMAX_THREADS=1/2/4；至少既有7張有效圖，scan-like原HTTP400 budget先照原拒絕，不改門檻、不計入有效圖。新L6案例另加。
- 同固定來源及prompt SHA、seed43/temp0、相同slot/position/geometry，先輸出raw BF16與first full logits（沿已驗 L1 有界 capture/fixture，若需從獨立L1研究接線只合併已驗工具）。要求全部有限、每個scalar位元相同、原回答相同；只有 complete bit-exact pass 才能稱無損。若不同，先比較 FPCR / fenv (worker已驗rounding但flush-denormal等狀態仍須看實機)、前處理、MPS跨程序差異、原QK/softmax/PV。
- 真正性能比較關閉capture，1/2/4隔離公平重複，0–3文字負載覆蓋完整窗口才算；记录原生commands、wall/softmax/CPU/GPU wait、TTFT、背景吞吐/P95，安全記憶體及Swapout。不要用合成CPU速度外推全模型或跨slot服務。
- 先挑數值bitwise合格的2或4 workers中速度/服務品質較佳。未驗不推主線或部署。
