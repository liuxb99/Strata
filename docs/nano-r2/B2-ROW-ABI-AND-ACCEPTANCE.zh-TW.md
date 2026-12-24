# Nano Metal R2-B2：獨立槽的 row ABI、錯誤語義與可計量公平性

基準 B1 e7570c307102628edf27ca8c6efd10d541c2b486 保留。**B2 CPU/host 契約 PASS；device row batch / actual queue overlap / real generated output / DMTP5 多槽 / HTTP 多槽 / 32–256K 硬體 SWAP、延遲與安全共存全部 NOT_VERIFIED。** 現役 Nano 8080 維持，無 GPU、無模型載入、無核心/Metallib變更。

## 為什麼不能重用舊 T 當 batch rows

- nc_kernels.metal:1343–1351 nc_dsa_kv_write 寫 pos0+t，同一 cache；1362–1372 DSA 排序範圍 pos0+q+1；1490–1493,2563–2568 MQA 長度同理。2442 GDP step 依序推同一 recurrent state；nc_engine.mm:2239–2268 GDP buffer offset只有 gdp layer 編號，非 slot。2273–2308 DSA 直接綁單層 KV handles。nc_kernels.metal:3532–3581 MTP ring pos 同樣單序列。若把各獨立使用者當連續 token，會寫錯 KV 或掃錯 recurrent。
- Qwen4 fork main 3066cd 的 Window::run_slots 和 rinfo_ 已用每 row slot、獨立 cell/history parity/strides；Verifier::run_slot_rows 將各 row 送同一 window。Nano 需移植原則、不能直接移植 Qwen 的 GDN/attention layout。
- B2 新 nc_slot_row_abi.hpp 是未來真正 Metal row batch 的 **host ABI contract**：固定 64 bytes/16-byte alignment，slot/token/abs_pos/ctx_limit、K/V/indexer arena bytes base、GDP conv/recurrent arena base、lease generation。K/V/indexer採各層獨立 arena，GDP採完整 state arena，所有 stride使用 checked multiplication。每 slot 一行、必須共享同 owner identity、確切 lease generation、pos==next_position、ctx內、plain decode、獨立 fence ready；不把 Prefill 或 DMTP Draft/Verify 混入。
- 現有 B1 仍使用各 context 分開 Metal buffer/command queue。B2 probe 真正用 host row contract 驗證票證和位置，**沒有將這個 descriptor 傳給現役舊 kernels**。現階段只能觀察獨立 queue 是否真重疊，不能稱單算子共享帶寬 batched decode。

## Scratch／owner／狀態完整性

shared_handle_inventory/writable_handle_inventory 實際列舉 native MTLBuffer identity（immutable pack/quant tables/model DSA tensor descriptors之外，所有 writable scratch、KV/indexer cache、GDP states、MTP histories、proxy、MPS scratch）。CPU-tested disjoint_writable 拒絕任意不同欄位間 alias、writable 與 immutable alias、同 slot 重複 handle。明確允許 absent optional buffer，不跳過已配置欄位。FastLayer 的 KV alias 是自身正確 handle，另外核對其綁定。這比 B1 只核對同名欄位更強，實際 Metal allocation 尚未執行。
Lifecycle 現有 active(generation) 將真租約狀態接入 row readiness；無 stale ticket 或 uncertain slot 重進。

## 逐階段與錯誤回收

| 階段 | B2 現有候選 | 之後正式硬體與 API 的 acceptance |
|---|---|---|
| Prefill | 每 slot 各自 contiguous tokens、序列 prefill，記 host wall/native wait ms/first token ready；不是並行 prefill | 短/長異質 prompt、首 token/逐 slot prefill latency和交錯公平；單次 context clamp 拒絕而非降級假成功 |
| Plain decode | 每輪輪換 first submitter，先提交所有獨立 queues，再等待所有 fences，逐 slot GPUStart/EndTime/host submit/host observed completion/max inter-token gap；host row ticket/position/receipt 完整才提交所有 host cached tokens | 對照同 prompt 同 seed 原本單槽 token identity；異質 context，真正 overlapping interval；各 slot t/s、aggregate t/s、TTFT/TPOT P50/P95/最差、GPU 獨立負載；吞吐須另報且不只看 overlap。probe 的 host observed 是觀測上界，非GPU實際完成 |
| DMTP5 | B1 可配置獨立 ring/context history/HROWS/IDSM/proxy 與 shared immutable drafter，但 B2 no DMTP execution | 每 slot 獨立 draft offered/accepted/acceptance rate、verify T、各自 accepted count/rollback history/position cache；greedy exact parity、長上下文/續請求、不同接受長度及拒絕時抗串擾。不得將兩slot verify rows 連成時間軸；需獨立 ragged group ABI 後再做 |
| Fairness | probe per-round rotate submission order，只減少固定先送 slot 偏差，非服務 fairness | 同時到達、短請求夾長 request、跨不同 phase 及 STOP/drop；每 slot queue wait單獨、最大 starvation gap、p95服務時間；不可延長現役健康檢查 |
| Error | command errors仍等待所有已提交 queue；未知 fence→全參與slot sticky poison，fenced error/invalid receipt→不commit、invalidate全部參與槽，重置才能重用；缺失、重覆、stale、錯 position、無效 sampled token全拒。沒有行級已證 commit就不部分提交 | Engine::run/run_cb原同步 prefill故障仍退出5（不是「可恢復」）；將來正式 pipeline 錯誤需保護所有受影響slot及owner，fence+owner identity+normal exit/teardown 證據才回收；取消某槽不得當所有槽 STOP |

## 真 row kernel 最小 B3 順序（NOT_VERIFIED；不是本 commit）

先建立無模型的 native kernel fixture（需 GPU 授權，目前不做），記憶體可受控。以 B2 descriptor 的 per-row pos/offset 將 DSA K/V write/indexer score/select/MQA 改成每 row 取自己的 cache 邊界（不同 prefix）；再改 GDP conv/recurrent 的 slot stride 對應每個 gdp_i，按 row 只有 T=1 的同一時間點，禁止掃下一槽。然後串入 shared weight projection/MoE 的 row kernels 及 per-row argmax/采樣、penalty/bias/history，最後獨立 DMTP verify descriptor。成功需 exact realm：1/2/4 rows、不同 position、同 slot 邊界/錯誤隔離、跨兩次 decode、與逐槽基準的 FP/quant parity。真正降低 scratch／GPU workload 必須實測，同一模型只保留一份 immutable weights，future row batch scratch move/patch 前先證明無 alias。

## 本地只做 CPU / host 證據

- B1 lifecycle fixture extended: active generation only, stale/uncertain reject, race test PASS。
- test_nc_slot_row_abi.cpp **12矩陣** (1/2/4 slots × 32/64/128/256K) 不同位置/反向順序及各自 stride、offset/cap/epoch/token 長度邊界、mixed phase/ready/fence 拒絕、錯/重複/missing receipt、跨欄位 alias/immutable alias/duplicate handle 拒絕，實跑 PASS。僅CPU ABI邏輯，**不是**記憶體或推理 hardware matrix。
- Objective-C++ host syntax exit0，O2 native arm64 host link exit0，使用 B1相同基準 pack reader/zstd object；build-nc-slot-b2/strata-nemochonk-b2-host SHA 3b377d8ac891107b174f1ab30c1f3898aa362f92c0b6e9e05d64e5767b68485d。未啟動此 executable，不改官方metallib/production/API宣告/服務。原 B1 commit 和 binary 不變。
