# R8-0 Mac 同槽真權重 T1～8 X0 實測驗收（研究）
裁決：**Timing PASS**，正常 native 完整量測及 profile 限定通過；**S8-0 baseline >30ms，停止進入跨槽 verify，先 R8-1 kernel 專項**；T5～8 跨 T 數值不等價，不宣稱保真／服務加速。原研究估計196～278tok/s仍為模型，不是此實測。
- 以 Claude d3200705ba83870ded687b8415a24ba728fb7f24 為研究分支 parent，保持原17份審查文件及原結論；只移植已實測本機 source9d9acf587ead1db7f814397f8b83ea45df74252d 的108行 benchmark 增量。唯一修改的 nc_engine.mm blob409ea2b08585492d85d72b1dd59deb939660c2a4（原 d320 blob8ca70089e551877d486e330deddb94a8a5a10e76），精確相同來源，不含R8-1任何未驗變更。
- Mac M5 Max，native candidate binary SHA46f5c539c3c7322fa3bb70cb3280f2bbe77b4c44d3fd4aeff25382fb4d6eb8e3，原官方 metallib SHA3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba，原模型 SHA2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c，單一model owner、Q4 KV、NC_MAP_RO=1、NC_REPACK=0、NC_TMAX=256、--bench x0-forward-r8 --ctx4096 --kv q4_0 --no-spec，沒有Vision、MTP、服務推理、跨槽或真4K prompt。正式256K服務配置未減量，85GiB正式policy未改；非service bench 不適用 slot-cap-gib，不能聲稱 native device allocation cap/峰值已量。
- **容量4096，實際 prefix positions0～7，targets positions8～15**。200測次/T，4次warmup/T不計。T=1～8 1,600 unique RID_GPU status4 Completed, finite GPU timestamps, 16端點數值收據。8個profile cells分開執行，每kernel單encoder/dispatch；host total/commit wait包含CPU和Profiling，不當 GPU duration。
## Timing（正常 native，非profile）
| T | GPU P50 ms | GPU P95 ms | host total P50 ms | max F32 absolute diff vs sequential T1 | argmax diffs |
|---:|---:|---:|---:|---:|---:|
|1|11.658|11.969|12.244|0|0|
|2|13.434|13.577|14.041|0.000005245|0|
|3|15.162|15.316|15.760|0.000005245|0|
|4|16.854|16.994|17.440|0.000005245|0|
|5|27.060|27.186|27.679|0.00919914246|0|
|6|31.551|31.654|32.195|0.00919914246|0|
|7|36.096|36.215|36.724|0.00919914246|0|
|8|34.275|34.393|34.909|0.00919914246|0|

T8=34.27531256ms >30ms，T5～8 與逐列基準有1,305,188／1,567,249／1,829,228／2,091,291位元不同；同T repeat bitwise exact且無nonfinite、argmax差0。這不等於跨T批次不變性；應重點修 T>4 legacy non-fused MoE/GEMV 路徑，完成R8-1安全與數值再實測。

## Profile（單獨 instrumentation，不攤回正常wall）
| T | GPU CB ms | kernel-counter sum ms | calls | MoE/expert named kernels ms |
|---:|---:|---:|---:|---:|
|1|11.608|14.094|369|3.332|
|2|13.311|15.897|369|4.865|
|3|15.072|17.691|369|6.364|
|4|16.654|19.350|369|7.637|
|5|25.170|36.686|481|14.366|
|6|29.052|41.481|481|17.080|
|7|33.440|47.656|481|19.779|
|8|31.583|41.653|481|20.218|

GPU hardware DRAM讀取量、Metal peak/device allocation、實際頻寬未驗；僅權重帳面 head logical855,638,016 bytes（非實際DRAM）及 per-kernel時間名單。不能由這個同槽 benchmark 宣稱服務吞吐、BLAS/GPU實際 bandwidth，亦不能把profile總和當正常wall。
## 安全及恢復
總整合依用户本輪明確批准的 exclusive R8-0 維護執行，原長穩 soak 35樣本後 intentionally interrupted。預檢4槽idle、Q4 KV、shared-ro；3次 warm gate strict free>=40GiB且主權重2477920/2477920、DMTP65644/65646 pages in-core。timing48次＋profile3次 direct OS samples pressure1，Swapout135268382 零增加，最小strict free41,281,945,600 bytes ≈38.45GiB。兩臂 exit0；原現役 combined 22:50:48 Taipei恢復，原行為保留。非舊R1、非更換本機正式source；恢復身份SHA見 evidence/restore-identity-hashes.json。原始私有路徑/配置/keys/模型不發布。本次既有正式8080曾按批准暫時中斷及精確恢復，不冒稱全程不曾中斷。
## 只讀重現與證據
兩組 stdout/stderr 分開保留，原始X0 log/OS收據不含模型路徑、私人內容或秘密，掃描後無需改數據；manifest含各檔SHA。完整 parser/source、全1600 GPU timestamps及8個profile cells、OS samples、native input/result、恢復身份及synthetic fixture另存。此處不分發二進位／模型／維護腳本／設定。GPU源碼已核 exact；運行須獨立審查和重新約定 exclusive model owner，先確保安全，不直接利用正式8080。
`bash test-parser-fixtures.sh` — positive、duplicate/status/arm/repeat/argmax五反例拒絕，synthetic parser控制不是GPU驗收。
`node parse-x0.mjs --stdout evidence/timing/stdout.log --stderr evidence/timing/stderr.log --mode timing --max-t 8 --iters 200 --arm off`
Profile改路徑、mode stage-profile、iters1。以上純CPU重放對保存 timing-summary / stage-profile-summary 逐字cmp相同，原始資料不變。
