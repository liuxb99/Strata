# R2 原始 Q4_K affine superblock 協同解碼

R1 NR2 8種真實 FFN shape 僅一種通過，禁止當作整體加速。新機制不是繼續調 output row 數，改為消除每個 lane 重複取得/解碼 Q4_K metadata 和重複讀取高低 nibble 共享的 raw bytes。保持原 144B/256值，不改權重格式，不轉成 affine MLX 模型，不新增權重映射/副本。

## 設計
原 NR2 4SG/TG、每SG兩輸出列的 arithmetic body 展開保留；另加 coop sibling，只替換 decode helper。原 g8=lane+32*b，因此每 SG 32 lanes 在一定 b 同處一個 256值 superblock：lane0 持兩個 FP16 scale bits、每4 lanes組的第一 lane 持 scale/min metadata、每低4 lane讀兩個32bit packed word，shuffle 給對應高 nibble lane。保留原 d*scale, -dmin*min, FP32 FMA，每8值 dot次序、每lane accumulate、simd_sum及 odd N最後列控制。所有 shuffle 參與者在同一個完整SG；has1在SG內一致；K256對齊、row bytes144B與 X float4對齊 guard 不變。沒有跨TG partial或重新排序。這只是去重 load/decode 假設，shuffle 代價可能反而慢，必須實測。

## 精度停止門檻
MLX #3235/#3860：FP32 NAX 路徑可能採 TF32 精度；不可直接將 M5 TensorOps 當 bitwise FP32。既有 stock MPS/FP16 staged 路線是合法基準，但不代表原 T1。普通 split-K 將改變累加關聯性，不能以其高吞吐掩蓋 T1 parity。TensorOps A8 由另外 lane 探索，必須保留獨立精度與實際品質驗收。

CPU mapping實測：56,064 decode值與獨立host/GPU layout CPU mapping bitwise一致，故意反轉 high/low nibble 負控制檢出41,745錯值；9,198 paired per-lane CPU T1 bitwise，FP64 normalized max1.09297869e-8，114 guards。Host syntax通過，runtime minimal MSL SHA afa4b58c37bee0a36bd1b67f324f80b820bfa4fa52d0437f41456c5c5c3f99cb。保留原 NR2 二進制相同數值路線。

## A/B/C
仍以實際兩個 FFN shape K6656,N19968 / K19968,N6656，T5/8/9/16，A stock、B NR2、C cooperative NR2。小型24組T1/FP64/tail，真實shape全值原 T1 bitwise，逐次 poison/candidate output重驗，3 warmup +16 seeded triplets，最大74.140625MiB explicit GPU buffers、544 CB上限。C 不僅須相對 stock median ≥5%及p95不退化，也必須相對 B median ≥5%及p95不退化（機制對照）。不因B單獨勝利誤判C有效。測試只在 root 授權隔離窗口透過 runtime source test執行，120秒TERM cap。任何 gate失敗停留stock，零production dispatch、無模型負載。目前GPU及效能NOT_VERIFIED。
