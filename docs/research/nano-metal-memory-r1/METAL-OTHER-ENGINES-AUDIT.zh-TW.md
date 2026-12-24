# Strata Metal 權重零拷貝靜態盤點（非 Qwen4；2026-12-24）

基準：官方 v0.2.41 / engine 0.1.93，Git annotated tag 5093a6d53e6080f672561fadfa55f790b116dedd → commit b931c30634583e5db46bb8ef95433b13d588c249。比對 Mac 已有工作樹 Git object 內容，不使用工作樹 HEAD 的實驗改動。沒有載入模型、GPU、服務、下載、修改或推送 Git。本報告的 PASS 限「原始碼路徑可核對」，所有實體記憶體節省 / 效能 / 新路徑正確性均 NOT_VERIFIED。

## 結論與各族分類

| 引擎 | 權重真正映射 | 必要/目前的複製 | 最小候選 |
|---|---|---|---|
| Muse-Glimmer 1.5 30B Metal | GGUF 讀取器有 RO 私有映射及 direct pointer，但權重沒有沿用 | 幾乎每張 2D raw quant matrix 另建 shared MTLBuffer 後 memcpy；向量解碼 FP32、selector BF16、RP/TILE_Q8_16 重排；tied embedding/output 未做別名 | 第一優先：原格式 2D raw 只讀共享 backing、不可寫片段；tied output 只讀引用共享；保持既有轉換和 eviction |
| Hy4-Flash 原 .strata | 原生 resident 整個 pack RO 私有 mmap + shared no-copy；不足時僅 trunk mmap | 低資源模式專家 LRU pread cache、預排列小型表與動態 scratch | 保留 warm/cold 策略，統一引用與 backing 統計，不能把串流模型強制全常駐 |
| Hy4-Flash GGUF | 不等於原 .strata；既有直接磁碟讀取 + 負載計畫 | 256B dense 拼接、16KiB對齊 shared destination、expert slot arena；Engram/embedding取行 | 可研究全量可常駐時 direct immutable views；保持 F_NOCACHE 串流和 arena |
| Inkling-2 Mini .strata | 原文件 mmap，Sec1 trunk+DSpark、Sec4 experts 分段 no-copy | descriptors / pre-oriented 寫入表、動態 state/activations | 既有條件保留，重用對齊/重疊 wrapper |
| Inkling-2 Mini GGUF/safetensors | 先合成匿名 RW arena，再 wrap；只是 CPU arena→GPU 無第二次拷貝，源磁碟→arena 仍複製 | native GGUF_RAW 專家重排與 body copy；非相容 quant transcode；Trunk section copy、pre-orient | 只針對內核可直接解碼且來源 contiguous 的 expert/tensor，先改描述符/offset ABI 並保留舊版，禁止一鍵關閉 transcode |
| Ling-3.2-Air Metal .strata | Section4 routed experts RO private mmap + shared no-copy | trunk arena / mat-stack、FP32向量轉換、MLA K/V重排、MTP同類copy | 先普通原格式 S_K 矩陣；拼接、MLA split保持；超長 section 護欄需處理 |
| DeepSeek-V4.1-Flash | GGUF map_ro 與 CPU lane read-in-place；GPU 不必然採用源page | dense upload staging + CUDA兼容memcpy、GPU expert slots、F32/F16量化、CPU arena及冷 SSD direct I/O | 優先純 raw 單裝置 trunk alias，整個 GPU/CPU/expert tier 不能直接合併；同Context residency是前置條件 |
| Flash-Next / Signal2 通用 Metal resident GGUF（Qwen4另案） | gguf_lite RO MAP_SHARED + Window::init no-copy shard；PLE/Engram可排除；chunk overlap | 容量不足才 ExpertStream dense＋expert arena | 保持現有 resident/streaming 路徑；通用 shared runtime已有大多數所需原語 |

## 精確來源及風險

1. Glimmer：engine/src/glimmer/glimmer_gguf.hpp:265、283、292–298、817–853，read-only MAP_PRIVATE，read_slice 會 memcpy，指標 API 已存在但 reader 壽命隨 load 返回而結束（持有者必須提升到模型 lifetime）。engine/src/glimmer/metal/glimmer_metal_ctx.mm:207–229 alloc_shared 使用 newBufferWithLength + memcpy；engine/src/glimmer/metal/glimmer_metal_engine.mm:381–406 load_mat_metal 先保留原 qt/row_bytes 後直接讀入第二份 buffer，:645–647 tied token_embd.weight 再呼叫 load_mat_metal（僅輸出tensor不存在時，非所有 pack），:368–378 FP32 norm，:409–435 BF16 selector（已BF16候選直接只讀）；:934–973 按 UMA/DF2/slot 選 RP_Q2/3/4 與16×64 TILE_Q8_16，:1012–1089 同步後 free old，:1094–1120 KV 擴充則重新讀原權重、釋放 repack。此優化的「lossless」為作者聲明，未獨立驗證；不得將所有 repack 關閉來換容量或認定更快。建議同一 shard 的頁對齊 source lease、offset view 和 immutable binding，所有 setBuffer offset=0 呼叫點及 tied/free/evict 需逐個稽核；映射至 loader local variable 隨便借 pointer 會 dangling。

2. Hy4 .strata：engine/src/hy4flash/metal/hy4_metal_main.cpp:228–255 映射整檔或 Sec1，依 maxBufferLength/88% recommendedWorkingSet 或 force_cold；:276–285 warm，:637–680 cache 依工作集與額外KV，再以 pread 寫 slot；metadata/prefill scratch 非只讀權重。engine/src/hy4flash/metal/hy4_metal_vision.h:113–122 同樣 RO MAP_PRIVATE + no-copy 原生 Vision shard，:194–210 必要 image activations。GGUF 異構路徑：engine/metal/src/hy4flash_gguf/model.cpp:23–39/44–131 單 shard tensor規劃、跳過 Engram/embedding/MTP處理；engine/metal/src/hy4flash_gguf/experts.cpp:45–89/138–183 動態容量執行；engine/metal/src/engine/stream.cpp:70 F_NOCACHE、:229–269 dense 256B 拼接後更新 offset、共享 destination；原註釋的「nothing in file cache」不能作實測物理零駐留保證。

3. Inkling：engine/src/inkling2/metal/ink_metal_common.h:354–357/445–472 RO file mmap/析構；:475–539 Sec1/4 page-aligned split + 最大 expert overlap/歸屬檢查，不是重複物理 backing。:648–692 規劃 native GGUF_RAW 或 S_K transcode、:695–749 MAP_PRIVATE|MAP_ANON / PROT_READ|PROT_WRITE 合成 arena 及 per-expert memcpy，最後才 wrap。:771–829 預排列消息/卷積/相對投影；這些 layout transformation 不能直接 alias。engine/src/inkling2/metal/ink_metal_vision.h:119–122 原 Vision file RO mmap→wrap，影像中間張量仍alloc。匿名 arena 合成 prefix、gate/up/down bundle，需證明原 tensor連續才可 direct 原頁；如果分散於多個張量/分片，現有 offset ABI 必須改成多個 immutable references 或保留合成copy。

4. Ling32：engine/src/ling32/metal/ling32_metal_main.cpp:128–137 單 S_K mat 可候選 direct；:139–155 mat_stack 必須拼接（或改 kernel ABI），:158–173 FP32 conversion，:174–192 對每個head切出MLA K/V 需重新排列；:262–297 trunk arena + 原 Sec4單 wrapper。:274–285 只有 16KiB 檢查，沒有如 shared helper 三參數 overlap 保證，不能強行跨 maxBufferLength。engine/src/ling32/metal/ling32_metal_mtp.hpp:84–85 K/V重排亦需保留。

5. DeepSeek：engine/src/dsv41/ds4_os.hpp:110–118 F_NOCACHE direct descriptor、:754–775 mmap(PROT_READ,MAP_SHARED)。engine/src/dsv41/ds4_model.cu:421–456 map file，:2183–2191 upload staged vector，:2194–2210 mat_gg whole raw copy (multi-GPU parts要另拆)，:2395–2453 float/f16raw有實際精度轉換，:2934–2963 file_experts 與預算分流、:6019–6103 MXFP4 GPU slots + CPU warm/copy，:6183–6224 copy_experts，:6655–6763 其他 experts upload。CPU mmap-experts on 不自動成為 GPU no-copy。engine/metal/src/dsv41/ds4_ctx.cpp:1–9/29–54 同 Context allocator opt-in（STRATA_DS4_METAL_CTX），不把 CPU 指標直接當 GPU 地址；engine/metal/src/mtl_rt.mm:1018–1036 能 adopt 同一 allocation，避免額外 wrap；這個 opt-in 不是將原 GGUF 直接映射給 GPU，也不能假稱已驗收。

6. 非 Qwen4 共用 Flash-Next/Signal2：engine/metal/src/gguf_lite.cpp:66–69 PROT_READ MAP_SHARED，engine/metal/src/engine/window.cpp:1196–1237 Window::init resident決策，:1239–1278 排除 CPU-only PLE，否則按最大tensor/一層gate+up+down span 以重疊 buffer wrap。：1308之後動態 scratch 必須另配。streaming用同 stream.cpp，不重做 Qwen4事證。

## 可統一的底層最小安全策略

共用 engine/metal/src/mtl_rt.mm:932–945 wrap_map / :947–984 wrap 最大buffer及完整span / :987–1011 wrap_ranges / :1018–1048 wrap或adopt。先重用，避免另造全系統載入器。零拷貝至少分三層：FILE_DIRECT（原始唯讀 inode pages→MTL no-copy）、ANON_ADOPT（已合成或轉換的匿名 arena→Metal不再第二份）、TRANSFORM_OWNED（新 layout/精度/可寫配置），另有 STREAMED_CACHE 和 UNKNOWN。不得把所有 StorageModeShared/同一ptr/MTL allocated 長度視為 File Direct。

* 映射只讀 immutable 源，不允許 kernel 寫、大權重 COW / 外部修改截斷或刪除；保留 inode/size/mtime/SHA原始證據。用 macOS 實際 page size，頁對齊 base+len、每張 tensor bounds、分片 offset 及量化 row bytes/shape/codec、alignment/overflow/alias validation；尾頁不要越過 file mapping 或 GPU buffer limit。共享同一 backing lease/unique allocation identity，偏移正確，任何 kernel 片段跨 chunk 必須有完整 span overlap 或拒絕。不能把重疊 Metal buffers 的 logical lengths 相加當物理 backing。
* GPU command buffer完成後才允許 release/unmap，避免 reader local lifetime、重複釋放/tied alias/跨 Context foreign residency、evict/reload race；新路徑 fail closed，允許精確複製 fallback 但逐一記原因。不得用 writable MAP_SHARED 去修改模型。
* 對 layout/量化變更：只有原 codec kernel 從原 byte order 原 stride 直接 read 才 file-direct；FP16/BF16/F32轉換、norm、split/stack/reorder、packed tile/rotate、quantization、GPU write scratch、KV、LoRA融合必須 owned buffer/分塊轉碼。Packed GPU讀取速度與記憶體增加取捨須用真實同輸出比較。
* 儀表：每個 model/shard/tensor 範圍、原始位元組、mode、logical handle id、source lease、unique physical backing identity（無 OS 證據 = NOT_VERIFIED）、deduplicated file byte range、resident/wired/compressed/file-backed/anonymous/swap / page fault / throughput / latency、temporary transform peak；Metal currentAllocatedSize / GPU addresses / Buffer.contents 等都不能單獨證明實體節省。不可把 RAM/GPU 或重疊mapping雙重加總；計算「可能避免」的 copy byte count只作估算。
* 實驗順序：第一輪只調查 Glimmer 原 2D immutable matrix/tied alias；同 tensor SHA/shape/codec、數值 readback 與原 byte 相同，source SHA前後一致；原版/native A/B特定量化同 prompt seed/output、logits（可用才比）、多槽KV增長、error cleanup、retire/reload、chunk boundary/多部分/惡意offset/未知codec拒絕測試。先孤立後全模型，對照 warm/cold、RSS/physical footprint、unique backing、Strata服務延遲及實測GiB；保護現行 H3/Nano、絕不重啟冒充節省。未有資源及授權不實測。第二輪 Ling32 raw S_K/DSV raw trunk；第三輪 Inkling GGUF/Hy4 GGUF複雜布局及分層容量。已原生RO零拷貝家族不要重做。

目前沒有任何新實機節省數字；以上是精確靜態候選及可驗證安全策略。
