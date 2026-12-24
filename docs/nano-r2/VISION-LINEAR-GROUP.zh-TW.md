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
