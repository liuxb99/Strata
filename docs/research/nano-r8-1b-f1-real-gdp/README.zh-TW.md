# F1 真權重選定 GDP layer0 微基準：追加證據
保留原 K0/F1 合成包 SHA6a12fcc188619b6ef71c4680b444ee1777df4928f3c185045cf42c53695d4b16 完全不變；此包獨立追加。來源 F1 實測延伸精確 commit 35f769477（完整 commit 見 provenance），df4246c 的原 Q8 MSL shader 796a6659… 無改變，另附 exact benchmark/parser/test delta 與純讀取可重播工具。

實際只讀取六個選定層0 GDP Q8 packed matrices 60,475,392 bytes，逐一 SHA 驗證、歷史 E1 packed row permutation，固定 synthetic FP32 輸入；非完整模型，無新增下載。256 GPU samples（每 M、兩 arm、16 次），144 row hashes，32 sampled FP64 oracle tuples historical exact，每次 active output bitwise exact 同 M、guard/finite PASS，權重末端 hash 未改。Actual Exit0，stderr空；原始 stdout/stderr/result/input/samples 原樣未改寫，guard pressure1/idle/Swapout零增量。原 summary 由 exact parser 獨立重播 byte-exact，parser synthetic 1 positive/16 negatives 另執行。

| M | Generic GPU p50 ms | Q8 dedicated GPU p50 ms | 比值 |
|--:|--:|--:|--:|
| 1 | 0.09190 | 0.08896 | 1.0330× |
| 2 | 0.10244 | 0.09279 | 1.1040× |
| 3 | 0.11352 | 0.09721 | 1.1678× |
| 4 | 0.12602 | 0.11071 | 1.1383× |
| 5 | 0.14481 | 0.12548 | 1.1541× |
| 6 | 0.16521 | 0.14871 | 1.1110× |
| 7 | 0.18523 | 0.16906 | 1.0956× |
| 8 | 0.20340 | 0.18717 | 1.0867× |

Logical packed bytes/time is not measured DRAM traffic. Only this selected group; no whole-model gain, serving throughput, all-layer eligibility, combined K0+F1, or production deployment claim. R8-1 previously failed numeric/full-model timing gate, unchanged.

- Reproduce offline `python3 verify.py`, `shasum -a 256 -c SHA256SUMS`.
- Original exact benchmark/parser/test bytes retained in source and exact code patch. Runner's original SHA separately recorded; portable source replaces **only** three machine-specific path assignments with environment variables F1_REVIEWED_SOURCE_ROOT/F1_REVIEWED_BINARY/F1_EXISTING_MODEL. This portable variant is not the exact historical runner and has not been executed. Exact historical runner can be obtained from commit; no private machine path published. Same safety gate/deadline/pins not changed. No model binary or credential included.
