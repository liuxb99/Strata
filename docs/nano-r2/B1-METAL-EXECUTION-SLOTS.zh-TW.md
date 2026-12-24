# Nano Metal R2-B1：共享單一載入的獨立 execution slots

**裁決：本機 source candidate / CPU fixture / Objective-C++ host build PASS；GPU、多槽實際重疊、單槽回歸、DMTP5 多槽、HTTP 多槽與 32/64/128/256K 共存均 NOT_VERIFIED。** 現役 8080 完全不動；不推未驗候選、不使用新模型、不更改 metallib。

Base `0e7a2bd979e5c27db4ea7c7ecaef2131cbfdf45c`; 工作樹 `research/nano-r2-metal-multislot-20261224`。

## 原始行為與正確方向

- `engine/src/nemochonk/pack/metal/nc_engine.mm` 的原始 Engine 同時持有權重、單份 DSA KV、GDP Conv/Recurrent、scratch、command queue、DMTP ring/history/proxy 與單份 serve cache。原 `READY ctx stop` 單槽；前次 HTTP 2/4 客戶端正確僅代表排隊，不是 native 並行。
- 官方 Nano NCX `engine/src/nemochonk/ncx/ncx_serve.inc:439–444` 同樣是 `READY ctx stop`；parked conversation cache slots 不等於同時 GPU slots。不可援引 CUDA 會話槽數冒稱 Metal 並行。
- 本地 Qwen4 main 3066cd `engine/metal/src/engine/window.cpp:311–314,508,1459,2009,2028,2694` 是 row->slot/position 資料表、獨立持久狀態與真正 row/window API；`engine/src/core/verify.cpp:6808` 驗證路徑。Nano GDP scan、DSA sparse attention、MTP verify 的 T 是**單序列**時間軸；把多個不同 slot 的 token 丟成 T>1 會跨會話污染。B1 保持原 metallib，拆出獨立 execution context，沒有假 row batch 或新 server dispatcher。

## B1 變更

1. 權重只透過原 `Engine::load/load_mtp` 載入。額外 execution context 只引用 owner 的 immutable Metal buffers (sec1/2/3/4, E8F, ONES768, DMTP sec1/3/4, MTP mask)、CPU tensor offset metadata 及 pipeline library（沒有第二次 map/reader/load、完整模型複製或重重量化；每個 context 的 handle 容器可獨立 swap_pack）。
2. 新 context 的每層 K/V/indexer K、CONVALL/RECALL、scratch、logits、token ring、MTP ring/history/hidden、proxy context scratch、MPS scratch 全部新配置，FastLayer 的 KV handle 重新綁回自身。PROXY_DVOCAB/CODES/SCALES 混有固定基底與可變動態行，複製小型已派生 head (~16 MiB) 以維持隔離，不複製模型。Child command queue 獨立。只從 pristine/fence-completed owner 建立，不任意克隆活動中狀態。原 Apple7 邊界避讓配置缺 multi-slot 記憶體證據，B1 拒絕該機型。
3. `nc_slot_lifecycle.hpp`：64-bit overflow/cap admission、獨立 cache/drafter 狀態、單 slot generation lease（舊 ticket 不可解新 request、未確認 fence sticky）。既有單槽 serve 的 cache/drafter state 移至同一 Engine 的 RequestState，原 GEN/STOP/READY 文法及順序不變。
4. `--slot-probe 1|2|4 --slot-cap-gib G --model <既有權重> --metallib <同一已驗證 metallib> --ctx C --prompts <既有原生 token 文件> --gen 2..64`：非正式 serve 的 native 候選診斷。要求 explicit cap、context 不可降、每槽不同名稱/有效 IDs/正確 context 上限；檢查 shared weight identities、mutable buffer identity 與 per-slot CPU sentinel、每追加槽以現有實際配置長度（page-rounded）預估+原生 currentAllocatedSize 回核，包含 lazy MPS buffers、8GiB reserve。每個 decode round 先提交所有獨立 queue，再等所有 fence，逐筆輸出 GPUStart/EndTime；只當 timestamps 真正重疊才算重疊。GPU timestamps 不可用或不重疊，不構成多槽並行。
5. 仍未接正式 API。probe先測 plain greedy（可載入 DMTP pack以評記憶體，但未實際使用 DMTP verify 並行）。不同 command queue 是否在此 Mac GPU 真重疊、是否有速度收益必須量測。下一階段若需單次真 row-batch，需針對各 slot 的獨立 pos/GDP/DSA/KV/verify row metadata 開發，而非把此 probe 說成 row batch。

## 128GiB M5 Max 下一實機 Gate（尚未執行）

只由 root 控制獨占正式硬體，現在 8080 Nano 256K+DMTP5 已部署、必須保護，禁止本候選另載模型或搶 GPU。等待另案切換/核准隔離時段、穩態/Director/原生准入，使用**相同已下載 IQ3 GGUF、相同 metallib、DMTP 對應 SHA**。每 slot 先做 32K，再 64K、128K、256K；先 N=1，再 N=2、4，各自獨立真 token streams；實際序列覆蓋應包含短/近滿、共同前綴不等於相同請求、不同 seed/取消/錯誤/重用。與原單槽相同 prompt tokens 比 exact output，pre/through/post 持續記錄 context cap、native/FP、free、wired、file-backed、compression、paging/pressure、健康/延遲、吞吐和 resource release。256K每slot DSA KV 粗算 2.5GiB（8層 × 1280B/token，32/64/128K 時分別0.3125/0.625/1.25），不等於完整 slot footprint。全部 scratch/DMTP/history/proxy及lazy MPS另計；Metal driver workspace、未歸因系統資源未知，不當記憶體保證。對 runtime 任何命令錯誤、missing timestamp、context 降階、壓力/paging、token drift 均如實 FAIL/PARTIAL/NOT_VERIFIED，禁止靜默退化假 PASS。

## 本機證據

- 指定 base 的工作樹，僅修改 `nc_engine.mm`、新增正常 C++ slot lifecycle header/test 及本文件，不動 metallib／AI Vision工作樹／main。
- CPU fixture `clang++ -std=c++20 -O2 -pthread .../test_nc_slot_lifecycle.cpp`：實際 exit 0，PASS 32/64 bit overflow、page align、明確 cap/recommended 兩線、兩槽 cache/drafter state 不串、24 threads 同槽 only one winner、舊 ticket 拒絕及未完成 GPU fence sticky。此為CPU，不是 GPU slot proof。
- host syntax `clang++ -std=c++20 -fobjc-arc -fsyntax-only -x objective-c++ -Iengine/include -Iengine/third_party/zstd-dec .../nc_engine.mm`：exit0。
- host O2 arm64 Mach-O link：exit0；沿用 base 已建的 pack reader/zstd object files，不重新編譯 metallib、無 GPU runtime 啟動。host binary SHA `b977c266b5386e5c7fc9a042d3e3d8a172ce99bfff56b28664a1235f53423a79`；不發布 binary。試驗 CLI尚未實際運行。
