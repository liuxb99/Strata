# R1 真實 FFN shape 三臂 A/B/C

R0 實測窄矩陣本機通過但未命中現役 Q4_K，寬矩陣 STOP。R1 僅加入 NR2 FP32 shared-X 兩獨立輸出列（每個 SG 共用 activation 讀取，但分別 decode 原始 Q4_K、FMA、reduce；尾列 odd N只寫一列），原 NR1 kernel 完全保留。沒有改原模型、FP32精度、Metal engine dispatcher 或現役服務；此研究仍僅 test-only。

實際使用的 FFN K6656,N19968、K19968,N6656，各 T5/8/9/16（對應 K4/7/8/15 verify rows），共8組。A stock 真實寬矩陣 k_mm_16xN_sb256 含 activation cast，B 原 NR1 FP32，C NR2 FP32。寬矩陣 T1 golden 使用現役本來的 k_gemv_quant NR2 路徑，而非只用窄矩陣 k_gemv_quant_nr1。

所有24組小型 GPU benchmark 先要求 T1 bitwise+FP64+tail。每個真實 shape 所有候選全值 T1 bitwise、首中末列逐 token FP64 spot <1e-5、tail sentinel；每次 timed arm 前 poisoning，候選每次重新比對 T1，全部 arm 尾列不得變。PSO 三臂預熱、3 warmup+16 seeded shuffled ABC triplets，每組57次；記 GPU/CPU各原始 sample。每候選相對 stock median ≥5%提升、p95不得更高；只有通過者才列為 shape research policy，否則 stock / STOP。若 NR2 比 NR1改善卻仍落後 stock，只保留機制證據，不部署。

實際 CPU tests: guard114，56,064 decoder values、9,198原 NR1以及9,198 NR2 CPU bitwise parity，奇數 N73，FP64 normalized error1.09297869e-8。Host ObjC++ runtime MSL conditional syntax PASS。新產生 minimal MSL SHA256 842fdf464f94e77cfba05f98e34dadbb2250a9e4db815aad5f5d118405ef4cd5。

顯式 GPU buffer 同時上限 74.140625 MiB（最大真實 shape，含 stock x16 scratch；另 IQ 約34KiB與驅動/compiler overhead），一次一份 synthetic W；CPU source/參考亦僅小量。CB上限544：小型40 + 寬矩陣 T1 32 + 8×(2 preflight+57 warm/measured)=472。由主控隔離 HOME 在120秒 TERM cap執行。這輪僅 source / CPU / host build，不宣稱 GPU speed、full-model correctness 或實際推理收益。
