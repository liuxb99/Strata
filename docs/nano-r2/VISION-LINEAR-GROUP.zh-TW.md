# L2：Pixtral 原生FP32 linear tile group（隔離候選）

基準 `5e3827b7b56f4fc22cd4bdd93348951498fb7850`；與 L1 attention tile group 分支完全隔離。同原 MPS `FP32 output`, BF16 全精度提升 FP32、GGUF weight slice、128列 output tile；不重新量化、不改矩陣乘法轉置/alpha/beta、原 softmax/CPU 路徑或預設。新增 `NC_PIXTRAL_GPU_LINEAR_GROUP=1/2/4/8` 單一 opt-in，未設定=1（原路徑）。此是全GPU願景的第一個可證明小步，**CPU仍執行逐tile pread、BF16擴展、output gather，非全GPU宣稱**。

## 原因及避免 alias 的必要設計

原 `nc_pixtral_linear.mm` 每個 output slice 讀入同一W buffer，提交MPS矩陣乘法後等待、CPU finite scan及copy 到 host candidate，再覆寫W。不能直接把多個tile加入一個CB而仍用同一W/Y：CPU在commit前寫W將污染先前encoder的資料。新路徑採每group獨立 `W[j],Y[j]` slot（最多8），單份共享 immutable FP32 input A；原單份raw BF16讀取scratch循序重用，GPU只讀已擴展且直到成功fence前禁止覆寫的W。MPS matrix同原 shape/stride/transpose、每tile輸出不重疊、host拼接同原。每group hold MPS wrappers + op 對至少2個encoder/fence；所有 GPU buffer保留至終端 fence。未提交前每tile與提交前查 cancel/pressure，直接棄未提交CB；已提交只允許在終端 fence後檢查，再查cancel、finite 對整候選。錯誤不publish局部projection，保持 `output.swap(candidate)` at final。@finally遇 committed/scheduled補wait；極端裝置失效/二次wait exception仍NV。取消最多需等8個tile的in-flight workload，牆鐘上限未量，不保證固定毫秒。

預算：實際每多一tile分配 `4*tile_n*(k+m)` B（weight+result）；既有 raw 單份、A單份、全host candidate 單份，沒有整套FP32權重展開。正式 `forward_plan` 用 `k=8192, n=8192, tile_n=128, m=N` 保守上界，另外 `64MiB*(group-1)` 供未知 MPS workspace/descriptor 上界預留（不是實體backing量測）；原base 64MiB reserve仍保留。額外staging+reserve全加到原required，且linear plan每次按實際shape重新證明 staging ≤ explicit budget；非法group/budget不足fail closed。同一 config 用於 engine preflight 與實際encoder；不提高現有vision budget、壓力或cap，沒有調整其它模組。

## 同步與工作量預估（僅依原始碼，非速度實測）

patch16，30 layers × 176，末端merger16 + projector24+24 = 5360 linear CB。原各數量皆為8倍數，group2/4/8將理論 linear CB 降為2680/1340/670。Attention CB維持原GPU softmax每tile1次（CPU軟最大仍2次）；本分支無L1修改，兩者不能視為已整合。

| 原圖 | patch N | 原 GPU-softmax + linear | group2 | group4 | group8 |
|---|---:|---:|---:|---:|---:|
|448²|1024|9200|6520|5180|4510|
|560×700|2000|13040|10360|9020|8350|
|1024²→1036²|5476|26000|23320|21980|21310|
|1540²|12100|50960|48280|46940|46270|

在真實GPU trace量 `linear_tiles`, `linear_groups`, `commands` 及read/expand/copy/wait/gpu_ms；不將command數下降外推秒數。權重read 277tensor總量、CPU展開量及輸出copy仍不變，目標先驗證fence成本。group增加保留的W/Y容量，actual Metal peak、實體Wired/Anonymous、MPS工作區、Swapout皆待量。若大型影像在既有預算下不合格，保持原group1或拒絕；不放寬閘門。

## 驗收狀態（源碼/CPU/host）

添加純CPU `test_nc_pixtral_linear_group.cpp`: 7 shapes×4 groups tile覆盖、最大輸入及尾部、slot唯一、offset、非法尺寸/group、stage budget少1B拒絕、取消/fence邏輯；synthetic 7×64 input/257×64 weight 的 BF16/F32 tile解碼及row-major組裝對FP64確定性dyadic oracle，8 combinations（含末1列）、錯列陰性。這是CPU組裝oracle，不代表MPS GPU parity。初步 `nc_pixtral_linear.mm` / `nc_pixtral_forward.mm` Objective-C++ host syntax 已成功；最終測試待低CPU安全執行，尚未有正式實機GPU資料，無full native build。下一階段 isolated fixture應從真正低容量本地synthetic GGUF header / tensor source執行同一 `nc_pixtral_mps_linear`，驗 F32/BF16 group1/2/4/8對獨立FP64，alpha/beta/尾部每列、錯誤/取消前後不發布、peak、原state不污染。不得拿CPU oracle冒充成功。

## 後續全GPU增量邊界（不混入本提交）

1. 純 linear projection GPU 中間保留：已有 MPS 可用 `MPSMatrix` rowBytes=`full_output_columns*4` 與每tile output offset 把多個tile直接寫完整 GPU activation（先用值域、stride、offset、alias 独立試），避免host gather。既有CPU consumer `nc_mmproj_rmsnorm`, RoPE, SwiGLU, residual/merge 需要 host vector，故不能直接刪除 readback。在同一GPU workspace內後續逐步替換 consumer，而不是一次改整張圖。保持FP32和BF16 weight staging，對結果 row-by-row/FP64不退化；需量測 full activation buffer 及 page accounting。
2. 下一個無loss operator候選：保留現在 RoPE cos/sin CPU F32 表，以原公式GPU FP32 적용；數值參考先用實際cos/sin固定 byte，逐token/head與FP64 dot、近零/ULP判定。RMSNorm現CPU雙精度sum若改GPU FP32 reduction可能有差異，使用補償FP32及高精度逐row對照，不把 float末位相同當必須但不放寬實際模型品質；不要盲移activation。
3. 先完成真圖每層Q/K/V/FFN/embedding trace、原FP64 independent oracle、logits relative L2、OCR與圖像理解品質，再測各group perf及Strata 4槽安全。既有softmax曾7/7 greedy相同卻首token logits相對L2最高27.39%，這是未關閉精度風險。此L2不能冒稱無損，未經總整合批准不正式合併、不部署。

## 2026-12-24 20:20 後：原R1恢復後 CPU Oracle 實測／host syntax

在總整合通知原R1恢復後，執行既有純CPU oracle：

```
clang++ -std=c++20 -fno-fast-math -O2 -Wall -Wextra -Werror test_nc_pixtral_linear_group.cpp -o /tmp/test_nc_pixtral_linear_group
/tmp/test_nc_pixtral_linear_group
clang++ -std=c++20 -fobjc-arc -fsyntax-only -Werror=format -Wno-deprecated-declarations nc_pixtral_linear.mm nc_pixtral_forward.mm
# nc_engine.mm 同樣 host syntax，包含既有 engine/include 和 third_party/zstd-dec。
```

全部 exit0：28 shape×group 覆蓋；8 BF16/F32×group（每組1799值）對獨立CPU FP64 assembly 精確一致；原budget不變，短1B/錯列/取消/故障分類反例通過。Host log SHA `ac42323c0040ccf3f1dd58f78c7e72ffe0204369968c2149291e80d6b26770d9`，host test binary `e97225dc88cd826d29efc403c8ed21649b2011118ab07a7ffb4acd09613763ca`；logs及SHA留 `evidence/vision-linear-group-20261224/`。實測是 **CPU oracle，不是GPU**。按 `nc_pixtral_forward_plan` 560×700 base572159232B、group2 644486400B、group4 789140736B、group8 1078449408B；1024→1036 group8 1957088640B；全部 plan estimates，不是實體峰值。

同時將既有 validated linear GPU 實作抽為 translation-unit-private template `nc_pixtral_mps_linear_tiles`，正式入口仍強制驗證source/header/size/shape/budget，再把原GGUF `read_slice` 綁到私有 reader；沒有公開任意 reader 或可由網頁/IPC調用路徑。Grouped and legacy tile math/staging不重寫。此抽取後 linear ObjC++ syntax 再次 PASS。新 `test_nc_pixtral_linear_group_metal.mm` 直接包含這個 production core、synthetic F32/BF16 bytes，不開任何 GGUF 或權重檔。測相同input+tile size group1/2/4/8 vs FP64 truth、slice邊界及read bytes、group/CB counts、6取消點、read fault、NaN nonfinite fault、原 public output sentinel不可更動；預設顯式 `--run-metal` N257、`--run-metal-long` N1025。新fixture source 已準備，總整合正在L1因果實機維護，**暫不編譯或執行此fixture**，GPU/真模型/效能/實體資源仍 NOT_VERIFIED。等原R1恢復後只做受控 native compile，另由總整合決定何時安全GPU驗收。

## 2026-12-24 20:33 原R1恢復後：原生建置成功

依總整合通知先前維護已完結，序列編譯 synthetic production-linear fixture 與完整host binary，兩項 exit0。實際命令：
```
clang++ -std=c++20 -O2 -fobjc-arc -Werror=format -Wno-deprecated-declarations test_nc_pixtral_linear_group_metal.mm -framework Metal -framework MetalPerformanceShaders -framework Foundation -o <isolated>/test_nc_pixtral_linear_group_metal
OUT_DIR=<isolated>/bin OBJ_DIR=<isolated>/obj NC_PREBUILT_METALLIB=<verified-local-metallib> NC_PREBUILT_METALLIB_SHA256=3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba bash ./build_mac.sh
```
嘗試nice 10被系統拒絕優先權，保留原log；沒有提升權限；實際單線正常優先級CPU編譯。前後load約1.7~1.9、`memory_pressure -Q` free percentage92%；非GPU峰值或業務保障實測。source `5a5edeac57ce6c10228e40d7031afe751619024f`，fixture binary SHA `8d5fa1a5a0e102451cfc210bf2fd66672fabe90d2e4db08684eeb0181f76d3c4`，engine version0.1.93 binary `120d7aa4bbc1b52a1591fdc6235821299aaf018366a6565dc5000993727c12b3`、固定metallib `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba` 核對一致。完整receipt位於 `evidence/vision-linear-group-build-20261224/`；取代先前fixture compile deferred狀態。總整合安全窗先顯式 `--run-metal` N257，未啟動本binary，不載模型、不跑GPU、不改正式服務。真實 GPU、BF16 quality、實際CB/physical peak與效能仍 NOT_VERIFIED。

## 2026-12-24 20:35：N257 小型原生 GPU production-linear fixture 實機 PASS

總整合在集中維護窗執行原已核SHA binary `8d5fa1a5a0e102451cfc210bf2fd66672fabe90d2e4db08684eeb0181f76d3c4 --run-metal`。獨立複核再次計算binary SHA一致；原始log 949B SHA `bd744cac29d664648b85497b6d63789c03958d9f3d6d772d5642b4dc6ad6a160`、exit receipt精確0（2B），逐位元複製到 `evidence/vision-linear-group-n257-20261224/`，保留原始內容及SHA。複核未再運行任何fixture/模型或服務。

同一 production私有linear core、無實際模型，m=7,k=64,n=257、tile=128，唯一group變量，兩種 native F32(type0)/BF16(type30) synthetic weights 的 8 組實測：

| group | F32 實測 CB | BF16 實測 CB | 各自 tiles | 對各自group1 CB減少 | 每種 max abs / RMSE 對FP64／max abs對group1 |
|---:|---:|---:|---:|---:|---:|
|1|3|3|3|0%|0 / 0 / 0|
|2|2|2|3|33.33%|0 / 0 / 0|
|4|1|1|3|66.67%|0 / 0 / 0|
|8|1|1|3|66.67%|0 / 0 / 0|

8/8 正常數值合成通過，兩dtype各6個cancel點、read fault、nonfinite fault均PASS，外部output sentinel不變。這適用本dyadic synthetic數值等價（非bitwise比較、非任意F32/BF16輸入、非完整模型/logits）。N257有效最多3 tile，不能說已測實際4/8 tile上界；`--run-metal-long` N1025未執行。fixture沒有計elapsed對照、亦無實體backing/peak／服務延遲計數，故不得從CB減少宣稱速度幾倍。原預設group1不變、未部署未改main；真mmproj BF16 embedding A/B、各層精度/最終logits、OCR和高品質門檻及長時間/資源物理峰值均 NOT_VERIFIED。正式模型GPU softmax先前相對logit L2最高27.39%的警告保留。只將本合成驗收及原生建置證據推研究分支，不宣稱整圖/模型無損。
