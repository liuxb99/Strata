# Nano Q4_0 P1 host row ABI／非有限資料診斷調研

基準 e53b71a48dd4d3e060c8991dda3cc129a3421541，已正式驗收的 Q4 GPU runtime 不變；本分支只修改未投入正式serve的 host row contract 與 slot probe。**沒有本輪GPU執行或部署。**

## P1 修前重現／修後驗收
原版 `nc_slot_row_abi.hpp:arena_layout` 將K/V硬編512B/row：4×256K時單slot單層K stride=134,217,728B，真Q4_0應37,748,736B。從 e53b71a 真實原標頭編譯的最小前測退出1，非假設。

- `KvLayout` 明確傳遞格式、K、V、indexer bytes；只接受FP16 512/512/256與Q4_0 144/144/256。未知/錯誤值拒絕，不把128維indexer默改Q4。
- `DecodeRowV2` 80B align16，格式與bytes在偏移64。舊V1沒有格式，不能作V2。所有SlotView各自帶布局，必須完全吻合Geometry。Completion重核每slot五種arena base、格式、上下文、既有receipt+fence；不能把中途損壞的舊offset當成功。
- Probe在prefill前逐個當前真MTLBuffer.length核 geometry，新增 `host_row_contract=2 kv=... k_row_bytes=... v_row_bytes=... indexer_row_bytes=...`。仍 `device_row_batch=0`；此邏輯arena不作正式GPU dispatch。
- 原生clang++ C++20 O2 -Wall -Wextra -Werror：V2 FP16/Q4_0 × 1/2/4 × 32/64/128/256K 24組獨立位置/offset、舊格式stride、錯K/V/indexer base、未知格式/非法row bytes、超界、租約與fence等反例PASS，原Q4 host、slot lifecycle、RID測試PASS。Objective-C++ host syntax -Werror=format PASS。所有本輪新實機probe/GPU運行NOT_VERIFIED。
- 正式 `run_multi_rid`、kernel、GPU codec、allocation、Vision、DMTP、85GiB門檻及四槽256K均未修改。

## Q4 非有限輸入診斷：唯讀 source triad（未實作）
1. `nc_dsa_q4_host.hpp:encode` CPU oracle在寫出前檢查原值、FP16 scale finite、reciprocal finite，失敗保持目的block不變；這是測試oracle，不等於GPU已保護。
2. `nc_dsa_q4_msl.hpp:nc_q4_write` GPU把原F32投影轉half，simd max得到scale、rint轉int，**目前缺失明確的原始非有限／轉half溢出檢查**。NaN/Inf進入int轉換，雖可GPU命令正常完成，無法用command status證明數值正確。這是可重現源碼風險，不宣稱真模型已出現。
3. `nc_engine.mm:encode_dsa`／`fast_dsa`共用Q4 writer，服務prefill、general、plain decode、DMTP verify皆受影響；其後K/V讀取及merge可用同時序的buffer。同步路徑 `run`/`run_cb`/`trace_flush`有既有完成fence；plain pipeline `submit_decode`先提交下一CB再等前一個，`run_plain`從OUTTOK讀並emit，含最後一個未發出的CB。Slot probe亦等待全部CB。這些是候選檢查點，不需每層新增同步。

### 最小後續候選（不改現行codec／不增額外GPU同步）
- 每slot獨立、每CB世代獨立的低容量診斷record（例如8個16B，和現有token ring一樣有lease/世代，但同步run_cb亦須獨立安全路徑），CPU在上一同record fence完成後才清零。不能用所有槽共用一個flag，也不能在另一CB還寫時從host提前清掉。
- 在Q4 writer同一SIMD內對F32原值 `isfinite`、FP16邊界 `isfinite`及scale/reciprocal有效性做vote。若錯誤，SIMD lane0才以atomic OR/atomic min記錄cause及最早pos/layer/K或V/block，正常資料不執行global atomic。不必新增dispatch或等待；索引器非有限另外記錄來源，不改其精度。現有GPU scale underflow（非零資料d轉half為0）屬量化資訊流失而非同類NaN，另列警告計數及真模型誤差評估，不能偷偷調整官方Q4 rounding。
- 非有限分支**不能做未定義int(NaN/Inf)**，可寫已定義的零block作隔離占位，但必須標記本CB結果無效，不能把它當真的Q4輸出。定位需包含RID/slot世代、logical token position、layer、K/V及block，未知的原始值不虛構；若要精確lane值，另受控debug capture。
- 在原有fence返回後，CPU消費相應record再決定提交token/cache。同步run/run_cb和trace都要檢查，plain pipeline先檢查前一CB**再emit**；因下一CB可能已排隊，若錯誤必等其fence，禁止使用它的token或提交受影響cache；不能完成的fence poison slot，交現有故障恢復。不能先清掉record或只在最終request統計，否則會將錯token發給使用者。
- 必須同步設計既有MTP verify、取消、context reuse、校準與probe等所有出入口，候選初期可fail-closed報診斷並沿既有command buffer error停用已污染slot。新增GPU保護正式上線前獨立測正常/NaN/+Inf/−Inf/有限F32轉FP16 overflow、極小有限scale、位置/層/slot定位、取消/同時兩槽/後續新request乾淨，和正常資料逐token及Q4 wire bytes零差異。效能須量正常健康路徑，不可宣稱零成本；SIMD vote有計算成本，但設計無額外fence。
- 不在本次P1變更中新增GPU buffer或修改writer；現役Q4未有該診斷PASS，後續獨立實機驗證才可升級。

Rollback：保留已部署e53b71a；本地候選不部署、不推main。Probe格式V1僅舊FP16可理解，本候選V2不得被誤作通用GPU ABI。
