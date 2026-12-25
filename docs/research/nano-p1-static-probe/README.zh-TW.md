# P1 static native allocation probe（研究候選、非服務）
基準 95f497a S1/S2 已驗收。從已接受且 host OFF/ON 編譯通過的前版 d86c0d3 獨立 worktree；未修改前版。Compile opt-in NC_EXPERIMENTAL_PREFILL_WORKSPACE 才可見 probe。CPU 75/75 exact argument/environment tests; default-off 展開與 base 完全一致（僅四處原語句 whitespace restoration）。未全量編譯、未執行模型/GPU、未讀模型、未部署、未 push。

## 明確輸入與停止
input-manifest.json 只是模板、不是執行授權。Supervisor 需填實際 inputs/SHA/known model receipt、先核 S1/S2、現役回滾與既有資源准入、獨立 reviewer 與維護授權，確保同時僅一套模型。嚴格 argv 僅八組鍵值；P=1/2/4、4 physical slots、ctx262144、TMAX2048、Q4_0、DMTP5 k1、history8、cap85/reserve10。NC_* 白名單必需 MAP_RO1 REPACK0 TMAX2048 S1/S2/AUDIT1 pinned MSL，僅可另有 NC_DMTP_HISTORY_ROWS=8。拒絕任何其他繼承 NC_* 輸入（含 P4=2、MTP override、debug、server/vision overrides），不使用正式 plist/獨立模型同時跑。此極小 probe 不載 Vision/Coordinator，不接 HTTP，刻意省略正常服務的 NC_RID_GPU_TRACE、NC_VISION_BACKEND=cpu、NC_VISION_CPU_STAGE=1、NC_VISION_CPU_THREADS=4 與 server flags，完整服務/TTFT/Vision/H3 仍 NOT_VERIFIED。
Native early gate 拒絕非明確雙分片名稱、已知三個原檔大小異常、非正式 metallib SHA，沿用現有 runtime MSL SHA pin。大型模型 SHA 請 supervisor 以既有受驗證 manifest 證明，不能在正式冷機量測前重掃模型檔污染 File-backed。保留原載入能力與 exact native capacity preflight（owner 初始化後、配置 children/banks 前；owner 初始化前的整機能力由現有 Director/Supervisor safety policy 判定，不造第二道 authority）。

## 實際初始化不是 zero GPU
原 load_gguf 的 trunk/expert repack 可能 dispatch（固定 NC_REPACK=0 禁止該路徑）；原 load_mtp 默認 proxy head 使用 run_cb 真實 GPU dispatch nc_mtp_proxy_pack_rows，waitUntilCompleted，初始化 fence 返回時須 status Completed 且 error=nil。Probe 直接記錄 actual p1_encoder_calls、清掉已完成 cur_cb 的引用；在 factory 前永久 allocation-only 禁止 new_encoder，所有 children 也只 allocation-only。沒有 text prefill/decode、影片、Vision 或 active lease。Native factory 完成後檢查 owner encoder count 不增加、child count=0、所有 E/cur_cb null。Source-only 分析不能當成實機 GPU counter；driver residency commit/requestResidency 亦不是 model inference dispatch。
原 nb() 將 MTP 初始化 base_buf 納入 owner residency set，可能因此延長該 staging 生命週期。Probe 捕捉實際 native identity（不追加 strong ref），核對 set 中若有額外未登記 allocation，只接受該 exact 65536-byte staging 身分/範圍，並納入完整 global_mutable registry，即使不是 coordinator resource；任何其他未歸因 allocation 拒絕，禁止假 PASS。原 set membership/transition 仍採 exact difference；strong row handles/banks 保留。

## 回執
P1_INIT、P1_BEGIN、P1_PLAN、P1_BUFFER+P1_INVENTORY（shared、retained_init、all4 private/small、all P full bank，逐 actual object identity/length/driver allocatedSize）、P1_RESIDENCY+P1_RESIDENT_OBJECT（owner before + owner及all children after actual set membership/count/allocatedSize）、P1_ALLOC_OK。所有 probe record 只表示 allocation/driver 狀態；不等同 physical residency 或釋放，不能相加重複映射當 RAM。成功僅到 allocation capture，不執行 inference；未知 init fence、post-capture error、poison 一律 fail，retain poisoned candidate 直至本 isolated process teardown，不 fallback/inference；supervisor 另行維護限時、OS壓力與回滾。

本輪只有 source+純 CPU parser；runtime actual memory、physical reclaim、GPU、TTFT、正式服務均 NOT_VERIFIED。無具體測試成效不得推送。本文件與 input-manifest 不能代替用戶維護授權或主任 reviewer。

## 2026-12-25 實機隔離配置驗收（後續更新）
前述 NOT_VERIFIED 為 source-only 階段。固定 S1/S2 正式基準、四槽256K、Q4_0、DMTP5 k1／history8，host OFF binary 與現役逐位元相同，ON 已獨立審查；原生 CLI 8 個拒絕反例通過。經使用者另行授權實際進行 P=4/2/1/4，四臂均 PASS_ALLOCATION_ONLY。

| 配置 | Metal actual device allocation GiB | 相對 P4 縮減 GiB |
|---|---:|---:|
| P4 A | 68.555313 | 0 |
| P2 | 62.436356 | 6.118958 |
| P1 | 59.376877 | 9.178436 |
| P4 B | 68.555313 | 0 |

獨立 reviewer 重新解析四份原始 native logs，確認 4 槽 private、小 bank 與 P 個 full bank 實際物件、原 residency set 前後身分、初始化已完成 fence、後續 encoder 0、模型兩分片實際映射身分一致。67 次 OS 樣本壓力均正常、Swapout 零增量。維護耗時36.846秒，原 S1/S2 8080 READY 已恢復（P4 history8）；未動正式配置或主線。完整權重全檔 SHA 依使用者指示未重掃，僅以現役相同真實映射 inode、檔案身分及 header 核對控制變數。原始主機資料僅留本機。

`actual-allocation-sanitized.json` 僅含去識別化數值、原始紀錄雜湊與配置版本。這是實際 GPU/Metal 配置容量（不是實體 RAM 釋放），探針沒有執行 text prefill/decode 或 Vision。持續 physical reclaim、TTFT、近滿256K、實際動態 lease/Director 借還、H3 共存全部 NOT_VERIFIED。不可作為正式服務切換條件。
