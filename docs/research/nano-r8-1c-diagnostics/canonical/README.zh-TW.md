# R8-1 精確算術診斷：以部署 T1 為準，不更動既有 T1

R8-1 真模型 S8-0 已停止：runtime OFF P50 T8=34.2827ms，ON=30.8758ms（>30ms）；ON T1 232189 FP32 bit diff/max5.24520874e-6；T2–4 與 OFF bitexact；T6–8 第6列 max7.62939453e-6 超過既有 5.24520874e-6 envelope。ON row0 T1–8 逐位元相同且與 OFF T2–4 row0 一致，OFF T1 row0 與 OFF T2–4 row0 本就不同，原有兩個算術路徑不能同時當作同一 bitexact canonical reference。未更動門檻、未啟動 R8-2。

根據實際 GGUF loader nc_engine.mm:919/1077，未設 NC_FR1（bench 禁用）時 W1 fr1=4，W2 fr2=2。原始 T1 typed nc_moe_fused_c W1 R4 nc_dot4_t 明確 fma(scale, dot4+dot4, acc)，W2 R2 nc_dot2_t 為八項 scalar left-associated expression；既有 dedup 的 generic IQ3 multi_dot 則使用兩 dot4 後 scale/acc，兩者不同。原 T1 norot 路由使用 simd_broadcast，dedup 路由使用 group SRAM，另須實測。初期「兩段均 R2」隔離概念未執行並已停用；本候選以真正部署 W1 R4、W2 R2 為參考。

此 patch 只新增 canonical specialized shader symbol，保留舊函式路徑語義與既有 host 未改。W1 canonical mode2 使用原 R4 明確 fma+dot4；W2 canonical mode1 用原 R2 同字面八項加乘式；R2/R4 geometry 獨立對照。仍在 group 外層解碼權重、重用給 count 1..4，不複製權重。算術鏈可能有較高依賴及 register 壓力，不預估加速率。K1–4 原 kernel 未改。

候選 shader SHA c52d0aca6c3b459ddc39fcaa85cd57c3fa54943068defe8b28ad4f0969223aa0。
真實非 dyadic fixture host compile rc0，binary SHA e259eee4226dbcf3228806a64ccdad0ba2e400eece05dbe3623742d68ae965c0；source SHA2a3db1c906403ad465e172ae28030c9e2db5d598ee06338c85c85d30c09bb0b1。獨立 reviewer 源碼診斷審查通過；下方為後續真機測試。

測試使用兩個真合成 IQ3XXS/S weight MTLBuffers 與真 GPU 索引地址/明確 useResource；stage1/2 確切 hardcoded W1/W2 矩陣形狀，非 dyadic 活性、half scale，32 grouped runs（codec×stage×cnt1..4×R2/R4）；每 token pair 真 old non-dedup T1 legacy run（stage1 R4/stage2 R2）比照所有 active output rows；舊 R2–R4 及現有 grouped 為 explicit negative/control，保留 bitdiff/max_abs/raw first mismatch；true old norot vs new dedup route exact idx/weight16 cases。任何 canonical hash 不一致或非有限、guard 違反、fixture 沒有區辨能力，返回 FAIL。只證明合成 fixture，不代替模型第一個差異 stage 或 S8-0。

所有執行只在 root 明確授權、獨立安全門檻；此 fixture explicit Metal buffer peak 小於10MiB，runtime compile/PSO memory 須由系統 watchdog 監控。不能啟動第二模型或更動8080。已跑以下合成實機，無全模型測試。無主線、無推送、無效能聲稱。

## 實際 Metal kernel 驗收（已完成）

完整 exact-source runtime library、真 native dispatch，rc0，aborted0。32 routed cases、16 route cases，canonical bitdiff=0、maxabs=0；現有 grouped 負控制 45,260 bitdiff、max8.58307e-6；legacy R4-vs-R2 負控制155,020 bitdiff。精確拆帳：

| 實際 stage | geometry | canonical vs deployed T1 | current vs deployed T1 | legacy R4 vs R2 |
|---|---|---:|---:|---:|
| W1 | R2 | 0 | 0 | 54,880 |
| W1 | R4 | 0 | 0 | 54,880 |
| W2 | R2 | 0 | 22,630 | 22,630 |
| W2 | R4 | 0 | 22,630 | 22,630 |

W1 負控制 max6.10352e-5，W2 current max8.58307e-6。此合成資料中 **只有 W2 grouped 沒有遵循部署 T1 之 scalar association**；W1 current 已 exact，不能將 W1 geometry 誤認為實測根因。true old norot 路由 16 cases idx/FP32 weight bitexact。實際 groups 使用 non-dyadic half scales/FP32 activations 及兩個真 MTLBuffer 權重指標。此證實 kernel-level arithmetic cause 與修正方向，不證明全模型首個不同 stage 或 S8-0 效能改善。

Native raw evidence SHA256：
0439b283bf300b67446718ed0c3038622890c431931e247bc862e7796098645b  native.resources.txt
727d4f58064c6ed92c3883a08d22e5c53b8a6dff130c2b458174dcaad2118002  native.status.txt
f9a2e83c5d8e724b6463d03ea20aab8dd7c6b78f21a00ccc20c4628e01e217d8  native.stdout.txt

資源：native 測試期間 pressure1、Swapout135268382 零增量，最低 Free=1526074×16384 bytes ≈23.286 GiB，未使用完整模型／未中斷8080。資料來自原始資源收據，無以 code/counter 估算冒稱實測。

## 下一步（未執行）

1. 對同一真模型 prefix 和 selected target positions 先取得未插入時間診斷的 logits SHA；獨立 stage trace 必須 final logits SHA 等於原對應 OFF/ON/seq 才解讀中間值。第一個差異若在 W2，優先 W2-only canonical，若更早則先查 mixer/route/dense。已量核級資料不直接推論全模型。
2. bounded microbench 隔離 W2 typed kernel exact current vs canonical，R2、實際 768×4096 shape、IQ3XXS/S；group cnt1..4、相同 active pair/row outputs，原始 pair 順序不變，驗證原部署 T1 bitwise。比較兩種受控權重 cache 情境：2 個及16 個獨立 expert buffers，後者約20MiB 權重，明確仍不是模型80 experts 或 DRAM traffic。預先建立相同 pso，warmup後交替順序、至少100真正 GPUStart/End samples/arm，同時報 median/P95；計時期間不做 CPU hash、檔案 I/O、模型載入。測試前後精度/guards 與資源門檻 mandatory。此測項尚未建立或執行，沒有可報速度。
3. 確認 W2-only 數值與成本，再做真模型同槽 profile/precision，仍須明確維護授權、原服務完整 rollback 和 S8-0 熱機 T8 <=30ms gate；不以合成 fixture PASS 取代真模型結果，不啟動 R8-2。

無 production integration，無 main/遠端推送。
