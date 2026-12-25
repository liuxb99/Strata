# 07 與 S1/S2、四槽 256K、Vision、DMTP、Director、P1、H3 共存

## 1. 不動的東西

| 項目 | 怎麼保證 |
|---|---|
| S1/S2（`NC_MXFP4_EXACT_CHUNKS=1`、`NC_MXFP4_TRUNK_SRC_RELEASE=1`） | R2 不改它們的程式；manifest 只**讀出**它們的結果（`releasedAtLoad`、`noCopySpans`） |
| 四槽 256K、Q4 KV、DMTP5、CPU Q8 Vision、85 GiB cap、reserve 10 GiB | 兩分片、DMTP、vision projector 在 manifest 都是 `ACTIVE`/`ACTIVE_CLOSED`，Reclaim 計畫與執行兩層都擋 |
| Director 與所有常駐服務 | 不送訊號、不 bootout；idle-AI 路徑原樣（R2 不擴大） |
| 現有安全閘 | H3 的 strict free 閘門（AI-Movies-go `native_video_capacity.go` 與 Director preflight 都讀它）與 8080 的 READY 准入不變；R2 的 `real` 只讓 Monitor 說清楚，不降低任何閘門 |

## 2. P1 動態工作區

P1 static 已實測配置 −9.18 GiB（P=1）／−6.12（P=2），**持續實體釋放未驗**。R2 給 P1 的是收據，不是新機制：

1. bank 的狀態機（`nc_prefill_pool_contract.hpp`：Free/Leased/Draining/Retiring/Growing/Poison）每次轉換都寫進 manifest 的 `nano.p1.bankN`。
2. `Retiring→Free` 時擁有者做兩件事之一並記錄：釋放 MTLBuffer（`NativeAllocationProof.all_refs_clear=true` 後）或 `setPurgeableState:Empty`（E-W3 決定哪個）。
3. R2 回執把它當 `OWNER_RELEASE`，用 §05 的 O 判準量「真的還了多少」，不以配置量冒充。
4. `Growing`（H3 結束、bank 長回 4）時，manifest 先更新再配置，census 看得到配置前後的 O。

## 3. H3

- H3 前：admission（`run_all` goal h3）照舊；R2 多一步「先清點、再只對 `IDLE_MODEL`/`GENERAL_CACHE` 逐窗口失效，預算＝strict free 缺口＋margin」。
- H3 中：census 不跑（避免 vnode 與 CPU 干擾）；只 1 Hz 宿主帳本（`fbr_h3_measure.py` 已有）。
- H3 後：H3 留下的權重快取（R5 的 ~25 GiB）在 H3 結束後變成無人映射，會是 `H3_WARM`（若在 H3 前綴）或 `IDLE_MODEL`。是否回收由使用者的 `h3_warm_path_prefixes` 決定（現有設定，不改預設）。
- P1 與 H3：P1 的 Director 借還（P=4→1）不在 R2 範圍；R2 只保證借出時有收據、還回時有收據，兩張收據的 O 差就是 H3 實際拿到的空間。

## 4. 已知的衝突與處置

| 衝突 | 處置 |
|---|---|
| census 在 8080 工作中跑，模型頁在 Wired | 樣本標 ACTIVE，只給區間；Reclaim 計畫不受影響（模型本來就不可動） |
| MS_INVALIDATE 對 C 類檔時，H3 剛好開始讀它 | 每窗口重掃映射者與開啟者（現有 15 s／4 GiB 規則）；H3 執行中不排 Reclaim（Director 已序列化） |
| owner manifest 過期 | 整份作廢，退回 c083dd9 的保護規則（同資料夾＋`.gguf`），只會**更保守** |
