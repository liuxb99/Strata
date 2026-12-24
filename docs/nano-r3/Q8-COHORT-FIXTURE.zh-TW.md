# R3 Q8 純矩陣跨列重用隔離原型（未啟用跨槽）

- 基準 `f32a0c8185cb9831a12135ede268150acfd88c2f`；直接 cherry-pick 既有 `7a83525a89f6fd11c8d1ec46b77c58d9a1e318c7` 為 `c4c8f96b059095043cc7d277a8a73325e0bdd3cc`，沒有重寫該 Q4 host ABI 修復。原實際 K/V 144 B/row、indexer 256 B/row；4×256K每槽每層 K/V 37,748,736B；host logical arena 非 GPU offset。
- 不變更 `nc_kernels.metal`、正式 `run_multi_rid`、`device_row_batch=0`、權重、Q4 KV、門檻、Vision 或 DMTP。沒有啟動模型、不部署、不執行 GPU。
- `nc_q8_cohort_fixture.hpp` / `test_nc_q8_cohort_host.cpp` / `test_nc_q8_cohort_metal.mm` 只用現有 `nc_gemv_q8_0_1..4` PSO；`GemvP` 32B 與原介面一致，來源 `nc_engine.mm:1473–1490`, `nc_kernels.metal:4428–4478`。真實 head 262144×3072 未載入。合成 fixture 1024×3072、Q8 原 wire 34B/32 elements（3,342,336B），FP32 input≤49,152B、output≤16,384B，額外 guard 各64B。GPU 單份權重，不拷貝全模型；若正式使用，還需真正 proof RO handle/lifecycle；fixture 自身合成匿名來源並非實體零拷貝驗收。
- 所有 byte spans、K %256、偶數 rows、M=1..4、F32 alignment、Q8 code、no-acc/no-activation 檢查，短1 byte、非法尺寸、重複/非法列反例。使用 dyadic 精確值與 independent CPU 整數 oracle，4個不同輸入（含全零 tie/control）；依序換槽的 12 pair+24 triple+24 quadruple = 60 ordered subsets，對 NT1 逐位元（含signed zero）及 argmax，比 CPU oracle 逐數值，輸出未配置列與guard、權重和input不可變。交換行負對照。每次先完成 fence 才讀 host，任何狀態/時間戳異常退出，不重用。
- ABBA 10 paired repetitions per 2/3/4: sequential NT1 vs NT2/3/4，逐次驗值，GPU timestamp ms P50/P95、host harness wall P50/P95。host wall 包含完整 source sentinel驗證、CPU gather/readback，並非生產延遲；logical weight bytes 非 DRAM traffic；沒有把不同queue競爭加入這個microbenchmark。

## 已實際執行（CPU / host compile）
```
cd engine/src/nemochonk/pack/metal
clang++ -std=c++20 -O2 -Wall -Wextra -Werror test_nc_q8_cohort_host.cpp -o /tmp/nc-q8-cohort-host
/tmp/nc-q8-cohort-host
# 同旗標編譯及執行既有 test_nc_slot_row_abi.cpp / test_nc_slot_lifecycle.cpp /
# test_nc_slot_rid.cpp / test_nc_dsa_q4_host.cpp
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc test_nc_q8_cohort_metal.mm -framework Metal -framework Foundation -o /tmp/nc-q8-cohort-metal
```
CPU五個測試均退出0；現有 host `nc_engine.mm` Objective-C++ syntax `-Werror=format` 退出0。Metal fixture **僅編譯鏈接**；GPU NOT_VERIFIED。現機 `xcrun --find metal` 不可用，無需改工具鏈或重新編譯 shader；原正式固定 metallib 可供單獨驗收，SHA256 `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`。編譯後 fixture SHA256 `7684b64eb9e2391700e9ea76212e72fa087eba9c32b4b6c5e1621779b6d9aa3a`（本次binary，不要求重建 bit-identical）。本次不附生成binary至git。

## 下一步閘門（另由總整合受控驗收）
- 確認 Mac 資源與在途任務，核 source + metallib SHA，再顯式執行 `test_nc_q8_cohort_metal --run-metal /approved/current/nc_kernels.metallib`。未提供flag不觸碰GPU。保留真實stdout/exit/前後資源。本 fixture 若不全等則拒絕合批，不放寬門檻。無正式模型、跨槽/perf acceptance。
- 後續同矩陣不同激活/shape的測試，真實 LM-head 與 GDP/DSA 的純投影只在新隔離工作樹試，禁止把獨立槽當單一語意序列 T=4（GDP state/pos、DSA KV/SEL 和 T1/T>1 nsplit 不能混併）。保持原4槽獨立狀態、已驗收Q4 layout；重用 immutable weight buffer，gather/scatter fence及lease generation。
- 接續正式 R0 U-PR-1 架構閘門：不同槽位置/提示詞、1/2/4、不同長度錯峰、取消/錯誤/fence失敗拒絕、每槽狀態無污染、greedy全token 相同。量 total throughput、每槽 P50/P95/P99 TTFT / token gap，採有界 cohort wait、rotate+aging、單槽直接、避免長prefill或Vision飢餓；DMTP與取樣保留原路徑直到獨立驗收。合批收益目前 NOT_VERIFIED，不正式合併、不推未驗成果。
