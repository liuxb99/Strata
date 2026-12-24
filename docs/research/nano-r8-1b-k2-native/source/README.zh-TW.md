# K2a 隔離候選（source/host fixture only）
base ed524f6c4aa9a51d42aa0074f347d75d4035ba34，K0=7控制，不含 F1/K1。新增 compile-time routed-only specialization，保留真 K0 W1 noncanonical-flag（該算式已驗 T1）和 W2 canonical-flag、分組 ABI，shared 移到原 exact-width Q8 RL2。依序 routeW1→sharedW1→routeW2→sharedW2，保持 PSO_SET barrier、AQ split與UPD2、原 combine；未擴大 weight arena 或緩衝區。K2不做並行去重/indirect grid/fast-math。

執行 X0 專用旗標 NC_R8_SHSPLIT=0/1，只有 x0-forward-r8 + NC_R8_XSV_NT8=1 + NC_R8_K0_MASK=7 +新 exact runtime MSL SHA 才允許；0/1 同一 binary/source，prefix和sequential T1 legacy維持關閉。無旗標保留原路徑與舊 SHA 規格，serve拒絕K2，即使設為0。新 pinned shader SHA b5a33aca59cac045fc7251b9641f7fdb78e70499728dcf15f00ef571c8662baf。

CPU test 16個T1..8×stage1/2範圍與6無效控制 PASS。Native fixture host link exit0；**未啟動 GPU，MSL runtime/pipeline/實際輸出尚未驗證**。只允許 root安全窗口執行：
```
k2-fixture --run-k2-fixture <exact nc_kernels.metal> b5a33aca59cac045fc7251b9641f7fdb78e70499728dcf15f00ef571c8662baf
```
Expected 44 cases: T1..8×two IQ3 codecs×2 stages plus 12 fixed-ID E3 trace membership patterns (U=29/43/54 IQ3XXS,57/69/69 IQ3S). Synthetic packed weights、non-dyadic signed inputs、real shared full shape+actual IQ3 shapes、same buffers/slices、guard+finite+nonzero，requires entire output+guard byte equality fused vs split. Fixture routes multiple expert IDs to two synthetic banks **not representative physical bandwidth**. True old T1 canonical and whole forward must be rechecked through X0/C0–C7; no inference, independent native real model accuracy or throughput claim.

Actual E2 T8 mixed counters 14.556296ms includes both routed/shared and instrumentation, no actual K2 speed prediction. Fixed-ID same-slot T8 E3 U=1250, D=1152, logical spill=98 (not hardware register spill); direct grid unchanged; 56 extra dispatches/28 MoE layers, no new CB or large allocation. Real model A/B same host/source/flag only, unprofiled 200 samples per T and alternating independent run order, P50/P95+sequential row SHA=0 diffs before considering performance, then separate stage profile with named route-only and Q8 kernels (tag shared explicitly if timing aggregates ambiguous); extra dispatch/control cost within same CB, profile counter sum NOT wall. E4 actual counters if available, hardware register/occupancy/spill otherwise NOT_VERIFIED. If no genuine whole forward gain or exactness fails, reject. C0–C7 and actual long/four-slot/DMTP same-input are separate gates; no deployment/main.
