# E2 真權重 stage profile（診斷有效，數值尚未通過）
同一實機 Apple M5 Max，Q4_0 設定容量4096，實際 prefix8，位置8..15；不是4K真上下文，不是跨slot，非服務與端到端吞吐測試。E2 ON 精確 c55db355、runtime MSL 4.0 fast_math=0，已知R8-1數值失敗。原始stderr/stdout/result/input/samples完整不改寫。未複製計畫、機密設定、模型或路徑。prior-on含原200次/T uninstrumented control，legacy-r8-0含原profile。相同parser獨立重播，兩份輸出均與原summary byte-exact。原樣測量僅1次/T。
 
| Width | old GPU span | E2 GPU span | old counters sum | E2 counters sum | old expert | E2 expert | old multi | E2 multi | old single incl head | E2 single incl head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|11.6078|12.2459|14.0941|15.1404|3.3317|3.5677|5.6645|5.9039|2.7035|2.9310|
|4|16.6536|18.4012|19.3497|21.6902|7.6373|8.2966|5.7650|6.7981|2.9008|3.3490|
|8|31.5831|29.2416|41.6532|33.6780|20.2180|14.5563|9.5445|9.7579|7.6066|4.8780|

All values ms. Counter durations sum exceeds actual GPU CB span; counter overlap/instrumentation prevents additive attribution or comparing these numbers with non-profile timing. T8 major measured diagnostic families expert 43.22%, combined multi+single 43.46% of stage sum. T8 count 481→369; T1,4 369→369. E2 all widths have 28 route/56 fused expert/68 multi dispatches. Expert stage T8 changed substantially; not a claim of speedup in uninstrumented workload. Multi-projection stage has not improved T8 in profile, projection M-specific and I/O reuse worth testing, not a predicted tok/s result. 
Exact prior ON fingerprints (all 8 sequential references, 8 aggregate, 36 per-row plus 8 parity) match profile; T1 bit differences232189 (max 5.24520874e-6), T8 bit differences1880010 (max 7.62939453e-6) vs corresponding historical ON sequential T1 references. Argmax unchanged; numeric acceptance remains FAIL. T1 canonical 0-bitdiff against deployed reference still mandatory; per-layer and state/DMTP/long context NV.
No deployment, no R8-2, no second model. Offline replay:
```
python3 parse-e2.py --profile-dir e2 --prior-on-dir prior-on
python3 parse-e2.py --profile-dir legacy-r8-0 --legacy-r8-0-replay
shasum -a 256 -c SHA256SUMS
```
