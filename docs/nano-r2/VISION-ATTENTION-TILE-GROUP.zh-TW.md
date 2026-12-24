# Pixtral GPU attention tile group 隔離候選（尚未GPU驗收）

基準 `5e3827b7b56f4fc22cd4bdd93348951498fb7850`。不修改 `nc_pixtral_softmax.hpp`、QK/PV 公式、FP32精度、官方metallib、CPU路徑、Vision/Strata安全閘或現役服務。環境變數 `NC_PIXTRAL_GPU_TILE_GROUP=1/2/4/8`；預設/未設定=1；>1只在 `NC_PIXTRAL_GPU_SOFTMAX=1` 合法，不靜默 fallback。每次預檢及真 encode 重核同一配置、影像幾何、budget。只在隔離工作樹，無正式部署。

## 資源與生命週期

- 原單個tracked shared 128-query score tile循序重用。每個 group CB依序 encode `QK -> GPU softmax -> PV`，再下一tile。MPS matrix 偏移完整、output持有每tile非重疊的 group row window；同一共享 scores 的生產/消費均不同串行 encoder，同一CB、明確 hazard tracking mode tracked；不開 concurrent encoder、不使用untracked resource、不重用跨CB未完成buffer。GPU實際MPS跨encoder排序/opaque workspace仍須測。每tile3個MPS matrix wrappers及2個MPS op保持強引用至終端fence；K/V及Q buffer則由head工作區持有。普通group1/CPU舊路徑保留。
- group 故障flag清零一次，現有kernel atomic OR累計；後續正常tile不清 flag。任何編碼錯誤或cancel出現在commit前，丟棄未提交CB；不觸及GPU输出，不發布本group；commit後等待本group terminal fence，正常完成後才讀fault；failed/unknown不讀共享輸出。`@finally` 若commit/scheduled且發生ObjC exception，試補wait，保留MPS wrapper；極端裝置失效/二次wait exception尚未實測與處置驗收，沿用現有錯誤上報，不宣稱所有fence故障能恢復。fault/error優先於cancel，不發布錯group；上層整個編碼失敗，不把已完成前幾group的局部host輸出當合法embedding。每tile編碼前、提交前、fence後及原正常迴圈仍檢查 cancellation/pressure；in-flight 最多8 tile，停止延遲受該group GPU workload/queue 限定（毫秒時間上界未知）。
- 物理預算：保留原同時host+linear/attention staging+64MiB reserve，新增`group_extra_output=(min(N,g*128)-min(N,128))*128*4` bytes（無額外score複本），另外每個實際並存extra-tile **保守預留64MiB** 給未公開的MPS workspace/descriptor/頁面等，不將 reserve 宣稱已配置或實測上界。在舊budget中直接扣足新增reserve及output（即使linear原本佔max；較舊算式保守）。預掃、aggregate已保留embedding及實時安全閘均沿用；若不足明確FAIL，不提高vision budget/總額。實體 backing peak與新group MPS內部額外容量尚未實測，安全窗後才量測。

## CPU尺寸/邊界數值與預估同步

40 個 N×group 覆蓋1、尾部tile及12100，檢查全部query row恰好一次、group內output無重疊/越界、有效scores長度及group上界。拒絕非法group、非法幾何、缺GPU旗標、錯位置、預算少1 byte。測試sticky fault/cancel/fence分類及原600×300精確預算314,663,040B（group1不變）。CPU合約PASS，尚不等於原生GPU資源安全或數值等價。

| 原始輸入 | patch N | group1 CB | group2 CB | group4 CB | group8 CB | base staging B | group8 staging B |
|---|---:|---:|---:|---:|---:|---:|---:|
|448×448|1024|9200|7280|6320|5840|328798208|799019008|
|560×700|2000|13040|9200|7280|6320|572159232|1042380032|
|1024²→1036²|5476|26000|15920|10640|8240|1438340480|1908561280|
|1540²|12100|50960|28400|16880|11120|3089771072|3559991872|

公式：linear chunk不改固定5360 command；attention 16 heads×30 layers×ceil(ceil(N/128)/group)。此表是static plan，不是GPU量測、秒數或實體backing；group8 相較新單tileGPU路徑全encoder預估 CB 下降36.5～78.2%。原本CPU softmax每tile兩次，不混比舊數字。group2/4/8最大新增exact output 64/192/448KiB，分別預留64/192/448MiB；小圖tile少於group最多實際並存tile數。計時日志保留 `commands`、`gpu_softmax_tiles`，追加 `gpu_attention_groups` 與 `tile_group`、begin `group plan` 各費用。

## 已驗證範圍

CPU `clang++ -std=c++20 -O2 -Wall -Wextra -Werror test_nc_pixtral_tile_group.cpp` 後執行退出0；`nc_pixtral_forward.mm`、`nc_engine.mm` host Objective-C++ syntax (Werror=format) PASS。總整合正式性能維護開始後完整 native build 受控中止 exit130（nice setpriority denied，不重試；新目錄僅 pinned metallib，無候選 executable）。原始host log、syntax、build receipt 和 SHA 在 `evidence/vision-tile-group-20261224/`；**完整 native build、binary SHA、GPU、真模型全部 NOT_VERIFIED / DEFERRED**，等原R1恢復后才按總整合安排。

## 下一安全窗驗收順序

1. Native host build（固定現有metallib SHA `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`），不載模型、保存binary SHA及compile log。先編譯 standalone `test_nc_pixtral_tile_group_metal.mm`（同一 production `attention()` 函數，`#include nc_pixtral_forward.mm`，與 `nc_pixtral_linear.mm` 一起鏈 Objective-C++/Metal/MPS/Foundation）。fixture源已備但未編譯/運行。
2. 安全時顯式 `--run-metal` 小N257測尾部及部分group；`--run-metal-long` N1025 才完整覆蓋8個tile與尾部。與group1比較整個16head attention輸出，max_abs≤2e-5、RMSE≤2e-6、cos≥0.99999；真實CB數同計畫。cancel注入 group前、tile前、未提交/提交後fence、以及首tile的NaN後接正常tile（sticky fault不得被清掉）。樣本是合成無模型；確認完整輸出、cancel後沒有發布、正常後續工作可重新開始。裝置故障/unknown fence需另隔離 fault-injection。
3. 再依先前獨立 FP64 oracle 對真 layer/logit/embedding、既定OCR與理解題組，group1/2/4/8不同尺寸同input同權重；測完整encoder latency/commands及各stage、真Metal allocated/整機實體峰值、swapout、Strata四槽延遲/吞吐及取消真正等待。優先group2，不把更大group估值當可用，超安全條件不執行；不降低既有精度門檻，不因一次速度變快直接合併正式主線。

## 2026-12-24 20:14～20:15：恢復原R1後，有限原生編譯（PASS）

依總整合通知原R1已恢復、壓力1、Swapout不增、Free29.70GiB，序列執行一次fixture compile/link再native build。`nice -n 10` 遭系統拒絕優先級變更（原log保留），實際為單線正常優先級，無其他編譯進程並行；沒有嘗試提升權限。編譯後系統 `memory_pressure -Q` free percentage 92%、load 1.71，非整機峰值或業務延遲採樣。兩項皆退出0；此項取代前文的 build DEFERRED 狀態，保留先前中止證據。

```
clang++ -std=c++20 -O2 -fobjc-arc -Werror=format -Wno-deprecated-declarations test_nc_pixtral_tile_group_metal.mm nc_pixtral_linear.mm -framework Metal -framework MetalPerformanceShaders -framework Foundation -o <evidence>/test_nc_pixtral_tile_group_metal
OUT_DIR=<isolated>/bin OBJ_DIR=<isolated>/obj NC_PREBUILT_METALLIB=<verified-local-metallib> NC_PREBUILT_METALLIB_SHA256=3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba bash ./build_mac.sh
```

候選 source `6ea781d19f83c90bda9ff4b104d5cb7623e3e453`，fixture binary `139a2f0c4819ed0075f31757bed925c0dec5b8483482344a572f0244417278ea`；engine binary `c16e27045d86afcf0340a25f5bc59f42b3afda742b1f6bd1ba094ee7ce4ca140`（version0.1.93）；metallib `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`。命令、原始fixture/native log及manifest在 `evidence/vision-tile-group-build-20261224/`。沒有啟動binary或觸及GPU。後續由總整合安全維護窗先 `test_nc_pixtral_tile_group_metal --run-metal`，小fixture驗收後再判是否進真模型。GPU、完整模型、正式無損仍 NOT_VERIFIED；總整合現有真模型 CPU/GPU softmax A/B 7/7 greedy相同，但首token logits相對L2最高27.39%，不可將一致輸出或本次compile宣稱整體精度無損，需逐層trace與高精度證據定位。

## 2026-12-24 20:18：N257 原生 production-attention 合成 fixture 實測（PASS）

總整合在集中單模型維護窗執行已驗 binary `139a2f0c4819ed0075f31757bed925c0dec5b8483482344a572f0244417278ea --run-metal`（本機binary SHA重核一致），原始 log 616B SHA `7bc4ee712da4993491e5a1d7600cac6778958497f54c67862b633cd99018756a`，exit 0、開始/結束 receipt 均複製比對一致，去敏保留 `evidence/vision-tile-group-n257-20261224/`。獨立代理未重跑GPU、未載模型、未改服務。此測試直接呼叫 production attention()，N=257、16 heads、每head三個query tiles；由fixture前測原group1 CB=48、總tiles=48，並硬閘比對group 2/4/8。

| group | 實測 CB | 對照原48減少 | tiles | max abs | RMSE | cosine | wait ms | GPU ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|2|32|33.33%|48|0|0|1|13.121|2.058|
|4|16|66.67%|48|0|0|1|2.597|0.499|
|8|16|66.67%|48|0|0|1|2.448|0.481|

3/3 合成分組數值相等（**不是逐位元比較**，不能聲稱 bitexact；此fixture不驗FP32 +0/-0 bits等）。5 個cancel點全部 PASS：1～4未提交 0 CB；第5點fence完成1 CB、published_groups=0。首tile NaN 後正常tile之sticky fault 負對照隨全fixture exit0 通過。這證明本受控shape同源 MPS/score reuse 有效，不等於實際全模型數值或服務性能。N257最多3個tile/group，group4/8有效group同為3，未觸及完整4/8 tile/尾部的大shape；`--run-metal-long` N1025 未執行。原group1等待時間未打印，不以此數據計真實加速倍數；wait/GPU時間單次觀測，group2/4/8差異不等於穩定收益。原模型GPU softmax首token logit 相對L2最高27.39%風險仍未關閉；保留預設 `NC_PIXTRAL_GPU_TILE_GROUP` 未設定=1、CPU/舊路徑及其他安全閘不變。只把本合成驗收標 PASS，長shape/真模型/高精度quality/actual physical peak/正式部署 NOT_VERIFIED。
