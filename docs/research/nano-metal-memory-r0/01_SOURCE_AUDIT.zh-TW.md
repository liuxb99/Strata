# 01 原始碼調研：上游 Niko1221/Strata 與正式版 a113f4a7

性質：**靜態原始碼分析，未在 Mac 執行任何東西**。行號指 `engine/src/nemochonk/pack/metal/nc_engine.mm` @ `a113f4a70625ccef9f81fd5c21f26d1325167ded`（除非另註）。

## 1. 版本關係

| 來源 | commit | 與 Nano Metal 記憶體有關的內容 |
|---|---|---|
| 上游 Niko1221/Strata main | `b931c306`（2026-12-23） | 單槽 `READY ctx stop`；GGUF 載入、DMTP5 Fast Partial-MTP、SCORES 上限、KV demand-zero、#10564 工作集降階。**無**多槽、**無** Metal Pixtral、**無** Metal `--kv q4_0/q8_0`、**無** Metal prefix cache |
| 本地正式版 | `a113f4a7`（Nano R2，2026-12-24） | 在 b931 上加 B1 execution slots（共享權重、每槽獨立可寫 buffer）、RID 多槽伺服、Pixtral BF16 按需編碼、Monitor；4×256K 實測 device 64.83 GiB |
| 本地 Q4 KV | `a67d38fc`（research/nano-r2-q4kv-deployed，08:52） | `--kv q4_0` 移植上游 CUDA 格式（144 B/row）。**任務開始前 2 分鐘已部署 8080**，device 59.08 GiB |

上游近 40 個 PR head（#11283–#11369）沒有一個對 `pack/metal` 有實質新改動。GitHub Issues/PR 網頁本環境讀不到（robots 拒絕），所以 Issues 只用原始碼與 commit 內引用的編號（#10360、#10564、#10643、#10644）。

上游 `pack/metal` 歷史中與記憶體直接相關的 commit：
- `01e9652f` cap SCORES scratch、KV 用 demand-zero buffer（不 memset，見 1149 行）。
- `ab73e9fe` (#10564) 依 `recommendedMaxWorkingSetSize` 降 TMAX / ctx、工作集太緊時自動停 DMTP。
- `8b9c89c0` (#10360) section 4 分塊。
- `f3c54335` (#10644) M1 上避開 2 GiB 位址邊界（`on_boundary`，1135–1151 行）。

## 2. 官方參數（上游 Metal 已有）

| 參數 | 預設 | 對記憶體的作用 | 本研究結論 |
|---|---|---|---|
| `NC_TMAX` | 4096（正式 2048） | 所有 prefill 暫存與 T 成正比（每槽 T=2048 約 2.79 GiB） | 可直接設 1024 省約 4.9 GiB（4 槽），但 prefill 變慢；被 P1 取代 |
| `NC_REPACK` | 1（正式 0） | 0=trunk 原樣複製；1=trunk 轉碼（+0.2 GiB）；≥2 也轉專家（增記憶體） | 維持 0 |
| `NC_MTP_WINDOW` | 16384 | DMTP INT8 ring，16K 只 8.1 MiB | 不值得動，會影響接受率 |
| `NC_MTP_HOT_EXPERTS` | 512（≥36 GiB Mac） | 512 時 DMTP 專家 zero-copy；64 會改路由 | 不採用（影響草稿品質，省得少） |
| `NC_MAX_WS_GIB` | 系統建議值 | 只影響降階判斷 | 不採用（屬放寬或縮減） |
| `NC_SEC4_CHUNK_MB` | 16 GiB 上限 | 只影響 .strata 分塊 | 與 GGUF 無關 |
| `--ctx` | | KV、SCORES 與 ctx 成正比 | 不得縮減 |

本地 fork 另加：`--serve-slots N --slot-cap-gib G --vision-budget-mib M --draft-k k`、`--kv fp16|q4_0`。

## 3. 上游 CUDA 已有、Metal 沒有的功能（可借鏡設計，**不混用參數**）

- `--kv bf16|q8_0|q4_0`（`nc_main.cpp:127,788-791`，`nc_engine.hpp:49`）：block-32 DSA K/V 量化，上游宣稱「up to 3.55x smaller」。本地 Q4 已移植到 Metal；**Q8_0 尚未移植**。
- Prefix checkpoint：`NcPrefixKvTracker`（`nc_engine.hpp:102`）追蹤實際寫入 KV 的 token，與 `PrefixCheckpoint`（`nc_engine.cu:757`，存 pos、tokens、每層 GDP conv/ssm 快照）配合。Nano 是混合架構（32 層 GDP 遞迴狀態 + 8 層 DSA KV），前綴共享 = DSA KV 列共用 + GDP 狀態快照（每槽約 30 MiB）。
- Host RAM conversation cache（`ncx/ncx_serve.inc:425-560`）：parked conversation 不是同時 GPU 槽。
- Elastic CUDA VMM：把未用的長上下文 KV 顯存借給專家快取。Mac 上專家已全部 zero-copy 駐留，沒有「Expert Arena」可借，概念不適用。
- Pixtral「zero-permanent-VRAM」：本地 Metal Pixtral 也已是按需（見 02）。

## 4. a113f4a7 的記憶體結構（重點）

1. **mmap 方式**：主 GGUF 與 DMTP pack 都是 `mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE)`（935、2718 行）。程式碼中沒有寫入這兩個映射的地方（靜態搜尋）。
2. **Trunk 是複製，不是 zero-copy**：`sec1 = nb(sec1_cursor)`（644 行）把 GGUF trunk（5.07 GiB，NC_REPACK=0 時原樣）`memcpy` 進新的匿名 Metal buffer（667-694 行）。複製時讀過的檔案頁留在 file cache。
3. **專家是 zero-copy**：未轉碼的專家用 `newBufferWithBytesNoCopy` 包 mmap 範圍（848-870 行），每塊 ≤16 GiB，範圍從第一個專家張量到最後一個，**中間夾著各 block 的 trunk 張量**，所以這些 trunk 位元組在 Metal 裡被映射兩次（一次在 sec1 匿名副本，一次在專家 chunk 的檔案映射內）。
4. **Residency set**：owner 的所有 `nb()` buffer 與專家 chunk 都 `addAllocation`，載入後 `commit + requestResidency`（909-915、2859、2880 行），即常駐。
5. **子槽（B1）**：`make_execution_slot`（3533 行起）為每個可寫 buffer `s.nb([src length])` 配一份等長新 buffer（`NC_SLOT_MAIN/MTP/PROXY` 巨集，3488-3499 行），KV 按 `maxctx` 全長配置，MPS lazy buffer 也預先配置（3590-3594 行）。子槽沒有 residency set（`s.resset` 未設），靠每次 `setBuffer` 的隱式駐留。
6. **Prefill 與 decode 共用同一套暫存**：每槽 `TMAX` 大小的暫存只在 T>8（`fuse_max_t`，1916 行）的 prefill/影像列或 MPS 路徑（M≥`mps_min_m`=128，1324 行）用到；decode（T=1）與 DMTP 驗證（T=k+1≤4，3310-3316 行）只用前幾列。
7. **DMTP 回滾歷史**：`RHIST`/`CHIST` 配 8 個位置（2799-2800 行），但只在驗證批次 T=k+1 時寫（`hist_on`，2268-2271、3312-3315 行），k≤3。
8. **Vision**：`nc_pixtral_linear.mm` 每次只把 BF16 權重的一個輸出通道 tile 讀進暫時 Metal buffer，用完即放；中間值是 CPU `std::vector`。永久配置為 0；`--vision-budget-mib 2048` 只是准入預留（4438 行），不是配置。
9. **准入**：`execution_slot_bytes`（3501 行）+ 固定 8 GiB reserve + vision budget，`run_multi_rid`（4430 行）建槽前後都用 `currentAllocatedSize` 核對。

## 5. Q4 KV 分支（a67d38fc）要點

K/V 512→144 B/row，indexer 仍 FP16 256 B/row，每槽仍按 `maxctx` 全長配置；實測 device 減 6,174,015,488 B（5.750 GiB），與本帳本模型完全一致（見 02）。精度證據只有合成 cos 0.996 與一題 32K needle；長上下文品質、四槽近滿 256K 為 NOT_VERIFIED（該文件自述）。
