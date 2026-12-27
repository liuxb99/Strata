# L1：Muse raw Q4_K 5–16 row FP32 verify 微型候選

基底 f625d0bb2da5179c35997cb307c104e03604ca15，現役源碼已保全。本候選不接入 production dispatcher，因此沒有隱含啟用；新 kernel 只可經明確 research test 入口使用。

## 上游實讀
- oMLX PR #6083: https://github.com/jundot/omlx/pull/6083 ，原實驗 affine8 G64（非 GGUF Q4_K），6–16 rows；兩路 end-to-end 小幅加速，最後擴展所有 stock qmv_nax 支援的 bit widths。原提交 7d77ac3，擴展 2b33273，merge e3d462d。不能將數值直接套用現機。
- oMLX #6913 https://github.com/jundot/omlx/pull/6913 ，a07276f00a90f200369230b34c7afa7ad27aeeb3。LICENSE Apache-2.0 blob f9ad266467e436d44150cc53ec6d5ce0a24dc242，qwen35_verify_qmm.py blob 3449d21fe5fcb5629ac61eb68309950c69ec7535：以 shape 特化及 stock/自有 microbench 選路，另一項 shared row scheduling 由其他 lane 負責。
- MLX #4712 https://github.com/ml-explore/mlx/pull/4712 ，c6abf0dbb4fc141fad739b32ae486c06728e49e5，MIT LICENSE 98ff47b9ef9d4ac9f1a4bde3db13dd27456c5ea1。當時 quantized.cpp blob d1ea7275585dfadbce7ea0bd08c47db1cf3633fe lines635+ use_qmv_mma 排除 Affine，NAX FP32受 TF32選項限制。不能錯當作今日 MLX stock affine 路徑，也不應為速度採 TF32。當前候選沒有移植這些低精度指令。
- Splash https://github.com/incoai/splash @9b9c018a3c98277a1c245917b24a96858ec18f5a，LICENSE Apache-2.0 d645695673349e3947e8e5ae42332d0ac3164cd7。歷史修正 f04ad4e806416547bee6becbecd38a55f4126998 的 runtime/metal/kernels/decode/linear_q4_sgmatrix.metal blob ec192bda9f8e6214c807dfd2e76fe55c1b33e626 採 BF16 bit trick 與 cross-group coherent split partials；其格式不同。這輪不採用 BF16 操作數或跨 TG 同 dispatch 發布，避免 Splash #130 所揭示的 coherence 風險。
- Strata #11082 https://github.com/Niko1221/Strata/issues/11082：第三方實測 Q4_K T14 verify 42.9GB/s，指出 TILE_Q8_16 排除 qt12。現役源碼同樣 T5–47 回落 k_mm_16xN_sb256 或 narrow k_mm_8xN_bs，FP16 staged。這不是我們的實測。

## 最小導入
吸收 shape 限定與多列共用 packed read 原則，使用 Strata 自身原 Q4_K g8 精確 affine decode 算式；無 MLX/Splash source 複製。每 SG 一輸出列，4 SG/TG，5–8/9–16 列模板，原始 FP32 input/accumulator，沒有 scale 重量化、TF32、BF16/FP16 activation、split-K、額外模型副本。量化格式、MTP/DFlash、KV、全局 ABI 不變。
- 保留原 T1 NR1 每8值 FMA、每 lane 累加、simd_sum 次序。不同 Metal compiler 優化可能仍有末位差：GPU bitwise 未通過即不得進入後續候選，不能放寬。
- guard 驗證 qt12、T5..16、K256對齊、144B/256、每 stride、buffer coverage 及 odd N。GPU 只接受 host 已驗證的 shape；不新增任何 production call。
- C++ portable CPU test 實際56,064 raw decode exact values vs stock host、9,198 共享列 CPU bitwise parity、FP64 normalized max1.09297869e-08；shape 114 checks PASS。這是 CPU 算術與 shape，不是 GPU 證據。
- 原有 Objective-C++ host syntax 與 runtime-source conditional syntax PASS。我們產生的最小 MSL SHA256 071634ecf01604a0b2b5d49618aec7b7caf2080dc4c818545e2a554f17c0855f。產生器只讀 repo 精確局部 shader 程式碼，拒絕覆寫、外部 include、IQ dependency。預編譯 stock metallib 照舊提供舊 kernels。候選以 newLibraryWithSource 僅在 test binary 明確 compile define 與 research env 開啟，禁止執行外部 source 檔。尚未執行 Metal compile 或 GPU commands。
- Native synthetic parity 測試從同一資料對照 T1 kernel，每個 T5–16 bitwise、末端 sentinel 及既有 normalized FP64 1e-5 gate；確定性核心成功後才允許計時。
- 初始 A/B 需 T5/6/8/10/12/16、K512/2048/5120/17408、N256/5120/17408，PSO warm、相同 weight/FP32 原輸入/stride，stock 真實 FP16 convert+sb256 或 narrow 與 candidate 分開記錄。總資料不超128MiB矩陣一次一 shape，不載模型；至少3 warmup+16 paired randomized trials，記 GPU/CPU time、median/p95、有效讀取 GB/s；先通 bitwise T1 + FP64 gate，再看 >=5% 中位數提升且 p95 不退化。若 register spill 或慢，停止，不接到 8080。後續基於實測研究可保留 FP32 的 split-K/原始 Q4_K affine tile。

## 明確限制
目前 MSL compile/GPU parity/效能/全模型 logits 均 NOT_VERIFIED；未使用 GPU、未改 8080、未動模型或原本服務。舊 T5–16 預設路徑未變，故無「已加速」宣告。

## 初始 GPU 時序執行器（尚未執行）
在明確的 GLIMMER_RESEARCH_Q4K_VERIFY_ONLY=1 之上加 GLIMMER_RESEARCH_Q4K_BENCH=1，只有 12 組小型 bitwise/FP64/tail 驗收全部通過才進入時序。初始 K5120、N256/5120、T8/16 共4 shape；最大 raw W14.06MiB、一次一 W，與上述完整矩陣計畫區分。每 shape 全输出 T1 bitwise、首中尾列 FP64 spot 驗收，3 warmup + 16 seeded AB/BA pairs。每 arm 單獨 command buffer、stock 含實際 activation FP16 conversion，候選 FP32；GPU timestamp/CPU wall 原始樣本、median/p95、候選有效頻寬，最少 5% median、p95 無退化，否則 STOP。無 GPU 提速聲稱。Host ObjC++ syntax PASS。
