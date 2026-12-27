# L2：自適應 DFlash K／旁路，CPU-only contract R0
基線 07cdd7fad7f1fe56b994213f33f15be152dd4da8。僅新增獨立 header、CPU test、研究文，未修改現有 Metal/CLI/模型/8080，無 Metal GPU 執行。未整合、未推理；實際 adaptive acceleration NOT_VERIFIED。保留原生權重及既有取樣規則。

## 官方與同硬體來源
- [oMLX #6913](https://github.com/jundot/omlx/pull/6913)，Apache-2.0 [a07276f00a90f200369230b34c7afa7ad27aeeb3](https://github.com/jundot/omlx/commit/a07276f00a90f200369230b34c7afa7ad27aeeb3)，主要 `omlx/patches/mlx_lm_mtp/batch_policy.py`, `fused_batch.py`, `packed_rows.py`, `omlx/speculative/dflash/drafter.py`; 第一手 diff 已讀。上游按 cohort 規模/verify rows 累積 step cost，忽略第一次 kernel compile，基於可信樣本/漂移重採普通 decode，依草稿前綴 reach confidence 分配 row，各作業保持 UID/獨立 cache commit。上游實測 M5 Max Muse 4-bit推薦取樣：單 coding118→120、4請求128→190、edit209→246，16K decode87→87，prefill765→817；與本機目標量化/硬體不同細節，不能直接比較。本實作採獨立 C++ CPU 整數 measured retained-token cost，沒有搬運 MLX ABI 或程式碼，未實現共享 row scheduler，不能宣稱相同效益。
- [oMLX #6771](https://github.com/jundot/omlx/pull/6771) `7e17a6860a61f7823b30c0a93d3e2d91127cf555`: `omlx/patches/mlx_vlm_muse_glimmer_compat/vendor/mlx_vlm/models/muse_glimmer/language.py`, `omlx/patches/qwen35_oq_a8.py`; native causal sliding window 替代 dense mask，作者 INT4 A8 prefill +2.5–4.64%。同 PR `cae1408e6c703c31e9a6253a3c9180201bd0dc8a` 保留 merged batch cache 滑動 mask；因此不能粗暴刪除 per-slot ragged position mask。
- [oMLX #6778](https://github.com/jundot/omlx/pull/6778) `beb2c7c1f5e6976ae548a4ae0f8aeadcb824c8ae`: `omlx/speculative/dflash/__init__.py`, `tests/test_dflash_batched.py`; prequantized DFlash config 漏失 quantization 欄位，導致原始 BF16 selector/conv 再量化，修正保持已發布精度。Strata GGUF 不直接使用此 loader；現有 Q8_0 draft descriptor 反映實際張量格式，不能因此宣稱相同 bug 或擅改。
- [Strata #11082](https://github.com/Niko1221/Strata/issues/11082) M5 Max 128GB 官方 issue: all-Q4_K 14.60GiB target/INT4 draft/k15，greedy code24→33.8 t/s，日文解釋/散文 sampled12.7/9.4 t/s（未附同 prompt OFF）。Profile target16 rows120–142ms、draft15–16ms，qt12 排除 tile 路徑，~42.9GB/s。最新464a7bd exact source仍排除qt12。這並不等於本機瓶頸已測。
- [Meta model card](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/blob/a0532f7263ee67f1e0a5f5c5fdcd50dd62fc9aa4/README.md) M5 Max ExecuTorch batch1 greedy K-Quant17GB26.6→50.2，非 Strata 同模型。推薦 sampled temp1/top_p.95/top_k64 不是 greedy parity workload。
- [Splash1.9.2 performance](https://github.com/incoai/splash/blob/main/docs/performance.md) Apache-2.0 32-core M5Max36GB official INT4 target，coding246/4request356/8K prefill1618；greedy reasoning off，與本機不同 model/quant/driver/benchmark。不得套用數字。
- 本機主控已回報 exact Unbound Q4_K_M/Q8 DFlash K matrix (同文本、reasoning): OFF23.9，K4 17.8，K7 19.5，K8 16.6，K15 15.9t/s。四臂皆負收益；K7現有較佳但仍低於OFF。故預設保留 target-only，研究門檻先證明某 K 的 elapsed/retained 優於同一配置實測 OFF。此為主控量測摘要，非 L2 重跑或獨立 raw 驗收。

## 原生路徑與不可省略證據
`engine/src/glimmer/metal/glimmer_metal_engine.mm` exact base `draft_propose` physical16，solo `generate` 2900 行 verify width=K+1、2947 截短 proposal；2875 `emit_one_width1(capture_taps)`，2880 `ingest_draft_taps`；1889 `note_draft_kv_write`、1927 `ingest_draft_taps`。K改變主要 target verify，不必然減少 draft physical cost。原 2984 先 ingest `accepted+1`，之後才按 max_tokens/EOS/callback 實際保留輸出；不能直接拿未保留 raw acceptance 或「完成」代替已提交資料。原 target-only BGEN 不可視為 DFlash。`metal_supports_tile_q816` 排除 qt12，尚未有安全 qtype12 新 kernel 方案。

## CPU contract
- `parse_adaptive_dflash_flag` unset/0 stock, 1 standalone opt-in；任何其他值 reject。未接 getenv 或 runtime。Eligibility greedy solo、無 suffix/penalties；未達保持 stock，不改 sampler/seed/prompt。只有帶相符實測 OFF profile token（caller pinned、非 cryptographic auth）和現有 epoch contiguous 2048 committed tap/fence proof 才開始測。
- 每 request 最多20次有效探索（4×[keep-taps,K4,K7,K8,K15]）。耗時必須包含 proposal+verify+taps+已完成實際 fence，正整數ns；分母為保留輸出數，非 offer/accept raw。要比匹配 OFF **以及** keep-taps width1成本均低至少嚴格5%才選K；擇最低總elapsed/總retained；選中後每4個完整 round monitor，如不勝OFF即只在本epoch轉 no-taps plain。無一勝出直接 latch plain。實際部署是否值得探索尚NV，本機皆負收益，不建議啟用。
- 無新取樣、無讀張量，計算只比較有界整數；每 arm 最多4樣本、elapsed≤60s, retained≤16，交叉乘積上限 <2^64。context≤1048576，DFlash需保留完整16行可寫以及足夠生成K+1；近邊界強制 keep-taps width1、不計 K sample。票據/epoch/position完全相符才能提交，單 outstanding；fence遞增，position與剩餘輸出一致，actual committed_rows==retained，terminal 截短不學習。偽/重複/錯 epoch/range/retention/fence receipt poison HOLD，不再重新開始或覆寫；由未來真正 owner 執行安全恢復。
- No-taps 一旦開始不能同 epoch 自動重新啟 DFlash，避免缺口後拿舊 conditioning；新 epoch 必須 fresh contiguous prefill/tap coverage + actual fence，否則 stock。新 native seam 必須確認未命中正常 route 可以安全 target-only 或重建，不能將 Stock 無證據當成新 adaptive admission。純 contract 不是實際 GPU provenance。實際 CANCEL after fence 關閉，terminal STOP/EOS/length 排除學習；現有 `accepted+1` 先 ingest 的 native 次序需要改成 exact retained commit 或可驗證回退，再實測。
- `PlainNoTaps` future native seam 必須同步標記 draft validity invalid，不能只停 capture_taps 然後 reuse old draft cache。保持目標 KV/output/sample authoritative；如下一請求使用 prefix cache 要實際重建近2048 tap coverage 或僅走 target-only。不得因 bypass 修改 target force-mm 或 repack profile 去製造假速度。

## 實際 CPU 驗收與限制
C++17 clang -Wall -Wextra -Werror -O2，另 UBSan -fno-sanitize-recover=all。242 assertions 兩組 PASS，純合成 duration/tokens/fence receipts，actual Metal fence未驗。測 default off、ineligible、錯 reference/tap、全負收益→no-taps、K7例勝出→drift→no-taps、near physical bound、錯 ticket/epoch/fence/retain/taps/duration、terminal/cancel、next epoch重建要求。沒有性能新實測、沒有服務/模型變動、無剛性環境旗標整合。原有 runtime逐字不變。
- header SHA256 432998a619eb0020719d978f9279123e625f82e2c26329145ea20361b797e047
- test SHA256 ebec78320a70f65b342a4cff67f6d8ee334a8149e4665bb8c00dea45d8203d1e
- stdout both SHA256 6fe8ff692333db965265af66eddaa8ee44ab0d536661a5bdbba581c75f326eaf

## 下一門檻
先獨立 review exact CPU contract。R1 native isolated source seam 先只記錄 full round cost、retained output、physical width、actual commit/fence/valid floor、profile identity，不改預設。K選擇與旁路另旗標，必須評估實際 OFF/width1 taps/完整 proposal+verify+taps、完全相同目標配置/repack/prompt/seed。每臂ABBA、不同context和自然文字/coding、同token & reasoning & stop/cancel/prefix cache，非greedy stock unchanged；plain 旁路重新啟用必須獨立 rebuild actual committed taps。沒有合格實測則保留 target-only，不假稱速度。四槽 DFlash另 native per-slot state/row geometry lane，未完成。
