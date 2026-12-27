# R0 GPU 實測裁決

主控以隔離 binary b326151feb3229d026590ba65ceff1e18eb2f2938dff693159f74ccaed26b182、af872d3169ea591a9bec1517fc18cd13f653a514 源碼，執行精確 runtime-MSL test-only 微型驗收。官方 metallib SHA256 24a488dfe71799e21d446b7c7fde0586c67484c705fb33fdae062dabc8f7d42d。原始日誌 GPU-AB.log（無 prompt、模型路徑或配置）。

12組 T5–16：T1 全輸出 bitwise、tail sentinel PASS，FP64 norm max 1.468e−8。
四組計時（stock→candidate, GPU median ms；p95同見原始資料）：
- K5120 N256 T8：0.371417→0.208771，PASS。
- K5120 N256 T16：0.583292→0.387021，PASS。
- K5120 N5120 T8：0.194708→0.230334，STOP。
- K5120 N5120 T16：0.238562→0.521042，STOP。

整體 exit1 是預期 STOP，非 crash。主控回報 Swapout 未增加、現役槽維持空閒。未載入模型、未改 production dispatcher。

## 現役 GGUF 實際矩陣
從前次已保存的 GGUF header metadata 純唯讀聚合，不讀權重：
- Q4_K: 52 gate+52 up (K6656,N19968)，26 down (K19968,N6656)，總130。
- Q6_K: 26 down (K19968,N6656)。
- Q8_0: 52×2 attn k/v (K6656,N256)，52×2 attn q/gate (K6656,N4096)，52 attn output (K4096,N6656)，head/embed 各1 (K6656,N202048)，共262。
- 因此本輪 narrow Q4_K 勝利在現役主模型不命中，不能部署或宣稱模型加速。下一輪只研究用之廣矩陣，N narrow 數據保留。
