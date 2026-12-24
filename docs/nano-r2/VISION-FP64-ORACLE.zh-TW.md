# Pixtral FP64 獨立數值驗收（研究候選，非模型實測）

基準 `b67f2c5ab288b2e9d18be7df0250340a7a8bca17`。不改正式 MSL、CPU/GPU 生成路徑、原畫質門檻、8080、權重或服務。依新要求以高精度獨立真值判斷品質，而非強制 GPU/CPU 浮點末位相同。

## 1. 分離三種誤差

- **固定 QK 真值**：相同 FP32 logits bytes，逐元素提升 FP64，先提升再減 row max，FP64 exp、補償 FP64 sum、FP64 divide。CPU 原版仍保留 `float` 差、`std::exp(float)`、double sum、總和轉 float 除法，來源基準 `nc_pixtral_forward.mm` 原 CPU branch。本 fixture 不把 CPU 原版冒充 FP64 truth。
- **QK+softmax+PV 真值**：固定 Q/K/V FP32 bytes，FP64 dot / sqrt(128)、上述 FP64 softmax、補償 FP64 PV。浮點 dyadic 輸入 deterministic；CPU A MPS QK→原CPU softmax→MPS PV；GPU B 在同一 CB QK→既有 `nc_pixtral_softmax`→PV。B fixture 額外兩個 buffer blit 保存原 QK/P，用以比對，不加入正式路徑。兩路 QK 各自對 FP64 並互比，P 比各自相同 QK 的 FP64 及完整 FP64、PV 比各自 P 的 FP64 和完整 FP64；因此能分辨 QK、softmax、PV 及累積誤差。GPU 的 FP32 scale 與 reference FP64 scale 也分開算入 QK 誤差。
- **模型 end-to-end**：以上只驗局部精度，後續獨立測試真實層、BF16 embedding 與理解/生成品質（下列方案），不能拿合成 PASS 替代模型。

## 2. 測試涵蓋與判定

直接 softmax 9 shape（1,31,128,256,257,1024,2000,5476,12100）×9 row，包含 ±1000 shift、equal、single peak、近 tie、極小量、極端下溢、±FLT_MAX。另逐次注入 NaN/+Inf/-Inf；GPU 必須回 fault 並將錯誤 row 清零、其他 row 正常（不能當真實 softmax 輸出）；guard 不改。全鏈 6 shape（31,257,1024,2000,5476,12100）×3 query×128 head width，與生產一致但不是完整16頭/30層。最大單次GPU fixture 合計buffer 約13MiB（K+V 約12.4MB，4個score≤0.59MB，其餘小；估算，不含MPS內部工作區）。無模型載入。每個指標皆記錄 max abs、max rel（|truth|≥1e-12，記錄排除及近零數）、RMSE、cos、FP32對FP64按原精度round-to-FP32 ULP hist [0,1,2–4,5–16,17–256,>256]、max ULP、FP64 非零但 round FP32 為零次數、nonfinite；cos 對計算微小超1作數學界限 clamp；signed zero 不作誤差。每個 softmax/PV row 單獨 gate，aggregate 不掩蓋最差 row。

本合成 fixture 硬閘：softmax max abs≤2e-6、RMSE≤2e-6、cos≥0.999999、每 row sum error≤2e-6、0 非有限/負機率；PV/QK max abs≤2e-5、RMSE≤2e-6、cos≥0.99999、0 非有限。ULP/相對誤差完整報告，不以極小值相對誤差無限或最後位翻轉自動判錯；相反，不能以 aggregate cos 掩蓋單row偏差。比較 CPU/GPU 各自對真值的數據，不單僅互相一致，不調整原模型門檻。本次尚未測 GPU，不先承諾通過。

## 3. 真實執行證據（CPU、原生 host compile）

```
cd engine/src/nemochonk/pack/metal
clang++ -std=c++20 -fno-fast-math -O2 -Wall -Wextra -Werror test_nc_pixtral_fp64_host.cpp -o /tmp/test_nc_pixtral_fp64_host
/tmp/test_nc_pixtral_fp64_host
clang++ -std=c++20 -fno-fast-math -O2 -Wall -Wextra -Werror -Wno-deprecated-declarations -fobjc-arc test_nc_pixtral_fp64_metal.mm -framework Metal -framework MetalPerformanceShaders -framework Foundation -o /tmp/test_nc_pixtral_fp64_metal
```

CPU 9/9 直接shape、6/6 host-only full-chain control（QK reference 按FP32 round→原CPU softmax→FP64 PV，明確不是MPS）、analytic uniform attention、ULP與錯值注入、無效輸入shape/非有限反例 PASS 退出0；原CPU softmax對FP64最差 abs2.66058e-8、max ULP2。Host-only chain 最大abs2.91864e-8，N=5476 收到真實 ULP 3371（近抵消的小值；該形状 max abs1.2978e-9，max rel2.9983e-4），證明 ULP 單一指標可能誤判；不虛構實機GPU數據。原生 Objective-C++ compile/link PASS，**未呼叫Metal**。新 fixture binary SHA256 `96f7df81053e4bd16453bbb71b73142ea6cf1f6950a684aa8d3933463e5f834a`、host log `345264624236adb4fbf82ba13291652ad9ae2ba6dde4fbae4c57c9ec181bce47`、原 MSL header `9bc5e3bc6a7e407f3ed1665ef8a19dad82428be8bce132985a2a79d0f039546c`。

下一安全維護窗由總整合核SHA、資源及現役後，顯式執行 fixture `test_nc_pixtral_fp64_metal --run-metal`（無旗標不觸GPU）；保存 stdout/exit、每 row 及效能/峰值。這是測試目標不是正式服務性能；B 的快照blit不計正式配方性能。若 gate FAIL 保留精確數據、定位運算，不放寬門檻。

## 4. 下一階段：真正模型逐層及最終品質驗收（NOT_VERIFIED）

1. 固定同 model/mmproj 完整 SHA、圖片 bytes、解碼 geometry/token 序列、相同指令/seed/context/MPS/FP32，A CPU 與 B GPU softmax **只切該旗標**。隔離候選先捕捉相同真 Q/K/V 及 logits 的少量 bounded tiles；覆蓋每層(0..29)、全部16頭、首/中/尾query tile、448²/560×700/1036²及上限1540²，依安全預算分批；回報實際覆蓋及未覆蓋。每份float spans帶layer/head/query範圍/shape/源SHA；在 fence 完成後輸出，避免讀 in-flight。敏感圖及原 tensor 留本機，不傳外部；不要收整層大 N² 矩陣。先用同一QK、同一P分離softmax與PV精度，再用FP64 QK/PV重播捕獲素材。標示資料來源 FP32 / BF16 及所用精度，不比較不同圖或不同量化。CPU/GPU對高精度 reference 各自逐row abs/rel/ULP/RMSE/cos，分層最差及 p95/p99，若誤差突然跳變/隱藏 NaN/Inf/正規化違約即 FAIL；相同輸入的 CPU baseline 允許少量末位偏差但不能用以放寬已定誤差界。未驗 layer/head 標 NOT_VERIFIED。
2. 每層 residual、norm、attention 輸出及最終 projector FP32→BF16 之前/之後成對抓取，避免 BF16 round 跨界誤判；報逐 token cos、最差 token/cos、L2/max abs、含 sign/round偏差數與累積變化。維持原 embedding cos≥0.99999 閘門，另看每 token 最差與 FP64 真值相對 CPU 誤差；不能平均分掩蓋低品質 token。不降低精度/切新量化。
3. 同影像編碼及文本輸入：捕捉第一輪語言 logits（全 vocab comparison或可重現固定 subset並明示coverage），報 top-k overlap、最大 logit abs/rel、logsoftmax/KL divergence（FP64 算）、top1與top2 margin；若 argmax 改變而 margin極小，記具體 token IDs、原值/新值及高精度解釋，不自動認定品質不退。固定多題 greedy輸出、OCR（發票號碼/金額/數量、繁中工程、英文、表格）、真值 CER/WER、語意準確與形狀/顏色，原正確不得變錯、 hallucination 不增。各題獨立報結果，未驗不宣稱PASS；若確有近 tie 差異由獨立 reviewer 裁決，而非只比最後位或自行放寬。
4. 與原版同條件 A/B res/時延：先背景空閒，按用戶准許的實際安全條件再並行文字，在同 binary/權重/slot cap/ctx/門檻下量 encode wall、QK/softmax/PV、CPU/GPU timestamps與queue wait、命令數/物理峰值/Swapout/Strata四槽TTFT/錯誤率。不能同載兩套完整模型；保護常駐、不重啟冒充回收。只以真實時序裁決性能，不用本 fixture 推估模型速度。
