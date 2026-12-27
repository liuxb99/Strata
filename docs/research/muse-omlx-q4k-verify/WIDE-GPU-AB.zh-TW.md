# R1 真實 FFN GPU 三臂實測

主控執行 source 3c15aa65611486d14cd3fc67b96c10c79e7ad6ca, binary SHA256 804810c9f38d4204c79801ea675b24c33b4b7b8d320095e70b9f344eb6addd85。保留原 raw log WIDE-GPU-AB.log。24組 odd-N 小型及8種真實 shape 所有 T1 bitwise、FP64 spot、tail、每次候選重驗通過。整體 exit1 是預設 STOP，非 crash。

|K×N|T|stock ms|NR1 ms|NR2 ms|裁決|
|---|---:|---:|---:|---:|---|
|6656×19968|5|.251604|.380562|.310146|STOP|
|6656×19968|8|.249916|.553063|.435687|STOP|
|6656×19968|9|.563583|1.008396|.789167|STOP|
|6656×19968|16|.378188|1.097896|.863375|STOP|
|19968×6656|5|.857187|.902167|.709083|NR2 PASS|
|19968×6656|8|.867208|1.253500|1.001271|STOP|
|19968×6656|9|1.113000|1.599021|1.417729|STOP|
|19968×6656|16|1.370166|3.212937|2.411937|STOP|

唯一 down T5 NR2 median −17.28%，p95 .860916→.732958 ms。不代表全模型收益，不部署。NR2比 NR1 多數更快，但絕大多數仍落後 stock；保留反證，不繼續 NR 增量掃描。下一輪採 raw Q4_K superblock 合作解碼，避免 lowering activation 或非法 affine 重量化。MPS/TensorOps/TF32 僅在能保持數值驗收時才考慮，不能視為現成 bitwise solution。

Raw 日誌有一筆 stdout 被 cache stderr 訊息插入，但數值保留完整，原檔未改寫。
