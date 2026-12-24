# Mac Qwen4 原生 Metal 記憶體回溯：Nano COW 修復不等同 Qwen4

2026-12-24，唯讀既有 source、技術量測、啟動規格；未啟GPU、模型、8080、測試或修改服務/Git。只保存去識別數值，無正常私人請求或原始日誌。

## 精確版本與實際模型

- 舊0.1.77 engine/0.2.29 product：c6957016d3345de2c4e1c8121cbf5f11dc6e0250。R0同PID自12/11運行，包含舊高footprint歷史。
- R21實際candidate SOURCE-COMMIT 823e25736610c475f7ef27608dfc0a245e228a97，在 strata-memory-recovery-20261220/strata-source-c6957016 保存。公開報告指出tree-identical engine source 587f020af34acc5e9d689fb53adb2d55b62d1c45，binary SHA256 1f049c3504385c1a2683f05a33fd96e08bc85ff91a98d6f66312b523af0ee816。3531a7c4895676581055266979ba22daa22a7009 是兩小時驗收文件提交，非build source。另舊初驗證據4c897b3c2bdbc567865ea5309c3dd42c3f1ea046。
- 實際Qwen4-35B-A3B-abliterated-UD-IQ4_XS原兩shard 20,516,282,464B（41層含MTP）及11,520,258,240B（唯一IQ4_NL PLE [128,160003584]）；R21既有衍生trunk40.gguf 19,922,402,432B（18.554GiB），獨立mtp-q2_0.gguf與同PLE表。不是Nano、不是Qwen3.8。模型檔體積不等同resident。~/AI/Strata HEAD870aedd9…較舊，不是R21正確source。
- R21真配方4×262144、native INT8 KV、MTP、prefill4096、reserve512MiB、expert-cache auto、research-native-kv/research-single-replacement opt-in；原模型不改。

## 1. 根因裁決：既有 Qwen4 主映射本來唯讀

確切823e257 source：
- engine/metal/src/gguf_lite.cpp:58–73：File::open用O_RDONLY，mmap PROT_READ,MAP_SHARED；舊Nano原PROT_READ|PROT_WRITE,MAP_PRIVATE模式不同。
- engine/metal/src/engine/window.cpp:911,934–980 resident直接wrap原映射；大檔內嵌PLE可排除。外部.strata expert區window.cpp:844–854 PROT_READ,MAP_PRIVATE仍為唯讀；R21實際沒有separate expert view。
- engine/metal/src/mtl_rt.mm:550–621 newBufferWithBytesNoCopy、Shared，超長檔用overlapping windows滿足maxBufferLength，不是全權重memcpy。
- engine/src/core/expert_source.cpp:889,1673,1875,6587也是PROT_READ,MAP_SHARED。匿名stream/metadata/scratch可寫mmap不是檔案權重COW。

實際vmmap只抽技術數值：
| epoch | physical footprint | 兩條trunk映射 | dirty/swapped |
|---|---:|---|---|
| 舊c6957016 12/20 |77.9G peak80.8G|每條1215967×16KiB=18.554GiB，r--/r-- SM=SHM,resident0/12534 pages|各0/0 |
| 舊precutover |80.1G|mapped file 38.0G virtual/202.1M resident|dirty0K/swap0K |
| 舊pre-second-cutover |70.0G|mapped file 38.0G virtual/35.0G resident|dirty0K/swap0K |
| 新R21 12/22 |32.6G peak39.4G|兩條各1215967 pages,R--/r-x SM=SHM,resident156120/1215967|各0/0 |

新舊MTP GGUF映射dirty0，MTP .strata唯讀映射亦無dirty。R21 startup顯示resident model_view_bytes=19922403328、separate_expert_view_bytes=0；PLE direct read=97233 rows/s。兩條相同檔案映射alias不能相加為實體副本。**Nano R1 35.46+1GiB dirty→0、Free0.45→37.93GiB屬Nano單變數真測，不可套到既有Qwen4。高footprint舊Qwen4權重已dirty0。**

來源：R0-MEMORY-LEDGER、vmmap-current-page-owners，R20/R21 rollback precutover/pre-second-cutover，R21 R22-strata-vmmap；只抽上述數字。

## 2. 66.2、80.1、32.97 的口徑

R21報告原冷66.2GiB／原熱80.1GiB、新冷29.4GiB／暖32.9GiB是process physical footprint。120個不同自然工作負載的中位原77.598→新32.940GiB（-44.658/-57.55%；早期87點中位32.960，與32.97附近記錄屬不同取樣窗口）。RSS反而20.026→51.275，process wired15.198→15.213；整機free24.666→2.009、file-backed19.157→45.353、anonymous42.844→35.838、system wired38.660→38.448；候選swap1.123GiB兩小時無增量。舊graphics charge64.8GiB（dirty18.7/swapped46.1）與IOAccelerator43.5GiB不同域不能加。新低footprint不等於60–64GiB可用，更不證H3共存。

已知兩項獨立修復：
- 5套generic FP16 K/V arena（main+4slot）舊共27.2348GiB mapping capacity；新每套generic metadata 479,908,096B、zero K/V spans/bytes，native INT8 Window真實state仍完整。虛擬配置不等於physical savings。
- Auto generic expert cache 10240 slots/16640MiB降至1500/2437MiB，名目差13.870GiB。因重啟與不同工作負載，不能將兩數相加或全歸於K/V（更不能歸COW）。
- 舊4×8K cold-prefix throughput176.1136t/s、候選warm-prefix231.7494不同cache口徑，候選fresh-prefix有外部工作污染；四near240K prompt needle及短流四路advancing證明slot功能，不宣稱同時四個滿ctx decode性能。

## 3. 實際 device/owner 分帳（R21 slots_init）

| 類別 | bytes | GiB |
|---|---:|---:|
| native model role1 (4 handles) |20,369,106,944|18.970|
| 主trunk view（已含在role1）|19,922,403,328|18.554|
| role1餘項 |446,703,616|0.416|
| native window scratch role2 |106,719,216|0.099|
| native state role3 |15,887,957,760|14.797|
| MTP weights role4 |342,186,288|0.319|
| MTP state role5 |310,533,632|0.289|
| MTP scratch role6 |3,094,156|0.003|
| native CPU virtual owner union |37,019,925,676|34.477|
| MTLDevice currentAllocatedSize |44,767,592,448|41.693|
| 兩域算術差 |7,747,666,772|7.216|

Warm snapshot owner union40,390,277,420B=37.616GiB/device48,139,239,424=44.833GiB；unknown role0增至3,353,640,032=3.123GiB。未知不是已證明leak、不能假定全prompt scratch。Context.allocated()累積alloc/wrap（mtl_rt.h:154、mtl_rt.mm:628–643 free不扣），不等於即時physical；owner union只是同Context CPU VA interval (mtl_rt.mm:226–255)，不是physical page union。不同Context、GPU/CPU aliases不能加總。

## 4. 剩餘節省候選（上限只代表gross配置）

**P1：剩餘generic expert cache 2.380GiB。** 真startup有id375 device alloc 2,555,904,000B、1500/1500 profile fill，而resident native讀原GGUF且separate expert view=0。generate.cpp:10115–10125已將auto cap1500。這是明確仍配置的候選上限，不證全部可移除；R21 generic access candidate_dispatches=0 但unknown_indirect_or_untyped_access=1，不能直接斷定所有路徑unused。Stream-only window.cpp:2096–2099已有purge generic weight copies，但resident沒有此釋放，而且checked native KV source914–918明拒stream/purge。不要設expert-cache=0或套bulk purge。最小候選是native-only route精確所有權及lazy generic cache，確認無讀寫、無fallback需求才不分配，遇未驗路徑fail closed。

**P2：Generic兼容weights約2.206GiB gross。** 真startup token embedding333MiB、canonical772MiB（252 canonical tensors skipped）、250 native projection matrices1153.75MiB。Metal native另直接讀W_。這些可能重複但未證全部live/unused，不能把gross直接當Free。先逐root owner trace區分 mmap/CPU descriptor/device copy/draft subset，能證未用才 lazy init；保留原主權重及安全fallback。

**P3：Metadata/暖scratch。** 5個metadata arenas 2,399,540,480B=2.235GiB，session.cpp:61–90仍含必要GDN recurrent/conv、QSA metadata/buffers、MoE/block scratch和PLE history。任意清整體會破壞session；分解可省generic duplicate狀態後才處理。Native state14.797GiB含master+4slot，window.cpp:1015–1133五個NSET是功能需求。Warm unknown role0 3.123GiB未歸因，先加owner tag、fence/reset觀測。resident prompt AB獨立alloc、stream方借arena (window.cpp:3570–3643)，不可把stream未驗path打開；若確證為閒置prompt scratch，研究fence-completed idle釋放/按需重建，量TTFT和pre-fill tradeoff。

**P4：小量轉碼/MTP。** Native HC Q8_0 80 matrices/178MB，window.cpp:1140–1197讀唯讀源再寫新Q8_；PLE conv F32/BF16→F16(1211–1225)。MTP window.cpp:2976–3069唯讀GGUF wrap、norm fold/BF16→Q8，以及106299-token draft-head subset copy；role4總0.319GiB。已有 small derived copies，保留已驗MTP，不為微小容量改權重數值。STRATA_HC_Q8=0不是COW修復，會改compute path/精度；另驗才能採用。10.729GiB PLE本來是direct I/O，不算完整Metal副本。

**P5：keepalive/residency。** mtl_rt.mm:47–56,107–150：250ms/120s keepalive逐buffer useResource，這段wired保活換取工具回合warmup延遲；pressure高才停，untrack刪allocation但commit在後續fence/run。是已知機制，不是已證舊80G根因。可另測縮短keepalive但不自動關閉、清cache或重啟，量TTFT與實際physical釋放。

**後續選項非本次最小修復：** Qwen4 R21 Metal真INT8 10,560B/token (generate.cpp:5879)、10 QSA層/2 KV heads×256 K/V，四槽Q4_0純理論省4.6875GiB、含master約5.859375GiB（不含padding/indexer）。Qwen3.8 Q4實作不等同Qwen4，原Qwen4金線INT8不變；不同稀疏QSA/rotary/DMTP/snapshot另驗，不能只加flag或改權重。

## 5. Claude最小實作/防退化和可執行A/B規格

用戶最新允許Nano R1驗收完成後安排維護切換，**每次僅一個模型 owner、原Nano及原Qwen4 profile/binary/金線可回滾**。先只讀查完整 source/owner；別修改已正確RO主映射，也不重新量化、不下載、不另開服務、不直接kill。具體：
1. 先固定原R21 Qwen4成功source/原四slot256K INT8/MTP/vision/Tool、model/engine/mmproj/PLE/參數SHA，單一載入；A原profile初始化+短/長固定輸入，記各generic/native owner root、clone/map/alloc/copy/fence/real currentAllocatedSize/physical footprint/OS ledger，vmmap只權重摘要及dirty。重測後再找未用的owner，若無確證則報NV。
2. P1單變數candidate native-only lazy generic expert-cache，僅在可證native不讀此cache且fallback fail-closed的已支持shape啟用；其他配置保持A。對generic path、未分類indirect/access、取消、異常/回退、每slot獨立、checkpoint跨layout拒絕作正負測試。P2兼容weights與P3 scratch各自獨立後續，未證不移除。不改RO mmap，不全局purge。
3. 原生CPU小fixture先證owner/fence/tag與未使用根的lazy allocation、unknown owner仍保護、異常/重入不誤釋放；真機只有Nano完成且root獨占授權試驗。不並載Nano/Qwen4，不把read-only調查當實機PASS。
4. A/B各冷啟、READY、短文本1/4路同prompt與seed、相同實際token數/greedy逐token/輸出比對、8K四路fresh-prefix(不混cache hit)、near256K真輸入的1/4 slots recall位置與各slot獨立keys、MTP verified drafts、工具/圖片及Vision→text、取消/續問/cache/restore。每項均記TTFT/prefill/decode/aggregate、drafts accepted、zero regressions。真GPU並行及長ctx與短測分開。A/B對比只接受同實際tokens/cache/負載，先做不降低原threshold的安全gate。
5. 主線驗收逐項：保持4×262144/INT8/MTP/vision、原權重SHA，壓力1且swapout無异常增長、Metal實際allocation與process physical footprint和整機free/anonymous/wired/file-backed/compressed分開；每個已移除owner的bytes與同口徑差驗證。拒絕/失敗/未知即保存證據回滾，禁止盲提cap或將file-backed全算reclaimable。測完恢復所需現役單一模型；256GiB機尚NV。

結論：Nano唯讀修復不適用於早已乾淨的Qwen4主權重。優先查已確認存在的generic expert/cache與兼容權重配置中的真正冗餘，再逐項修復；不以COW臆測、一鍵purge或重重量化換取數字。
