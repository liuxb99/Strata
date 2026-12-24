# Strata upstream-sync R1 ｜ 保全與整合帳本

2026-12-24，獨立研究，不部署、不改現役 8080、不覆寫主線。所有結果須以對應來源 SHA、二進位 SHA、配置、硬體和原始測試資料判定。任何未跑項是 NOT_VERIFIED。

## 固定版本及保全

- 正式倉庫 liuxb99/Strata：main 3066cd015288d66ca5580bb559300cd354543b1d（0.2.29/Engine CMake 0.1.77 source）。
- upstream Niko1221/Strata：b931c30634583e5db46bb8ef95433b13d588c249（0.2.41/engine 0.1.93）。
- 共同祖先 c6957016d3345de2c4e1c8121cbf5f11dc6e0250。原生 git 核對 diverged：fork 50、upstream 1762 commits；base→fork 49 路徑、base→upstream 2250 路徑；兩端同路徑 19（不是已證明的 textual merge conflict）。
- 永久備份分支 backup/pre-upstream-sync-20261224 與 tag STRATA-PRE-UPSTREAM-v1-20261224 均已遠端核對指向3066cd0。另有私有現役 runtime/含未提交變更的本機快照，單獨保存；不將配置、私有證據、模型、權重或 binaries 提交至公開 Git。
- 實際現役 engine binary SHA256 034f65a38ccd96373783c0378d33aa26b4c8806ca57857ef07cd5b1dcd65b7c7，production plist SHA256 0f2d6d5a4e72bec77ef27d41cdb61e3240d0a6d4fb52d65eaa38c459683eae1d，runtime SOURCE-COMMIT marker 823e25736610c475f7ef27608dfc0a245e228a97；不能將 marker 或 main 當作 engine 可重建身分。現役四槽 262144、INT8 KV，12:36 實機 loaded/4 idle、壓力1、Swap 406.56MiB、Swapout 無增。
- MAC-COEXIST-v1 基準在 h3-speed-project 標籤 3eb230c85707d45a4bee3d7d0ce38e0e815e1548，103檔 SHA 與離線恢復 staging 曾驗證，live boot 及四槽活躍推論同時 H3 非充分驗證。

## 完整分歧帳本

附原生 git 輸出的所有 1762 upstream commit SHA/subject、50 fork commit SHA/subject、2250 upstream 檔路徑及49 fork 檔路徑；overlap-paths.txt 19項與獨立 GitHub blob 比對一致。upstream-classification.tsv 是**根據標題的初步多標籤分類**，所有 commit 尚待逐項語義驗證、測試、依賴與採納裁決，不能以分類完成宣稱整合完成。上游新 engine 1330、terminal 538、app 244、tools 68、docs 53、其他17路徑。

## 初步優先序（全部未採用）

| 優先 | 上游 SHA | 目的 | 判定與風險 |
|---|---|---|---|
| P0 | 73cf2df12347cce778134b0c3bceef42513838c7 | Metal multi-slot logits row materialization / serial fallback | 直接重疊 window.cpp、prompt_chain；先保原多slot，再真多slot greedy/non-greedy/logit bias，未驗不替換 |
| P0 | efa72cd374b48c50d4278936d7b551f290635ae9 | 大 SSD spill watchdog 假超時 | conversation_spill、generate.cpp 重疊；原長ctx和安全資源防護不放寬 |
| P0 | 5457e45e04d877d45e7b5513a6664e934eca3725 | elastic KV slot-drop retry | generate.cpp 重疊，單獨驗證回復語義 |
| P1 | 642d27b6a5a3e8acfd5db6ee241a3ac509275efa | Qwen4 0.2.37 overhaul | 9條現有客製核心路徑重疊；含shared pool/spill/attention，必須理解全依賴，不能拆掉既有零重複KV |
| P1 | bd1947fdfd09ebde3c9ba57ef068a552bfff34ad | NemoChonk Metal IQ route | 另走 Nano R1 隔離；不能搬用現役Qwen配方，Metal vision、mixed F16、DMTP、多槽皆需獨立驗證 |
| P1 | 7b450ea02f12cd38858393debb491bb236924d89 + fcb393094d795815adb271dc55ef116a357fce1e | Glimmer repack & quant correctness | 上游不同模型實測，不能套用Qwen4性能；配套一起驗 |
| P2 | ab73e9fe6a4863b8a73b7745bdae727f3dd2f900 | NemoChonk recommendedWorkingSet safety | 僅該模型，不能放寬現有安全閘、關閉既有功能冒稱升級 |
| P2 | a4100c80f4fb… | Glimmer vision rectangular grid | 非Qwen4或Nano現役已證，保持模型隔離 |
| P2 | 497e8ae… / 110a897… | tool-name normalization／opt-in繁中stream | 驗證原API及工具輸出，避免修改語義 |
| P2 | 8adbe53… | Web redesign | 直接重疊 app.css/app.js/index.html，先保Monitor/Reclaim；不整套覆蓋 |

所有採納要保存 commit、衝突、變更、前後證據；先評估上游整體作為隔離基底後逐一保全50筆客製提交，與精準移植P0比較，不直接合main或重啟。

## 客製功能不可退化矩陣

| 功能 | 原基準／源路徑 | 防退化驗收 |
|---|---|---|
| Qwen4、4×256K、INT8 KV | R21 profile guard、generate.cpp、window.cpp/session.cpp/layer.cpp/conversation_snapshot.cpp | 固定模型與seed、4×262144+spec3+prefill4096；真實solo244K+4×240K needle、4×8017 prompt ×1536 output；KV原生owners/metadata-only5份零generic spans、dtype、MTP offered/accepted、save/restore/rollback；依現有驗收入口，舊腳本缺失就NV。 |
| 公平效能與記憶體 | R21 warm與cold prefix不等比；自然120分鐘證據 | 零外來流量、相同prefix-cache狀態／溫度，4路aggregate原176.1136 t/s基準；記錄per-lane時間/吞吐與同一條件Free/filebacked/wired/圍欄/footprint/Swap，不能用快取熱機掩蓋冷性能。 |
| Metal/資源安全 | window.cpp、mtl_rt.mm、runtime.cpp、Metal window_probe 等 | 現有 CPU與GPU適用測試分列；對pool in-flight fence、expert-cache、外部KV checkpoint/guard/attention-deny/zero-deny、pressure>normal停；不清全系統cache。 |
| Monitor | terminal/serve/server.py、web/{app.js,index.html,app.css} | 128 GiB守恆、GPU/RAM不重算，未知UNKNOWN；既有test_mac_memory_ledger、test_security、terminal-memory-ledger測試與真機對照；遠端敏感資料不洩漏。 |
| Reclaim | 現役R5 3066cd0 的 preview免home walk、上限40000；歷史實機25.69GiB真回收 | 無安全對象0GiB＋原因、A plan無副作用、逐檔回執、OS數值、Swapout不增；protected/active/identity fail-closed，0正式閒置程序回收仍NV。測現有test_mac_filebacked_reclaim、test_idle_ai_reclaim、test_fbr_h3_measure；不得恢復已取消的Director強制授權或把File-backed皆當已可回收。 |
| Director/H3 | 保留現有租約與協調可用性、H3資料真值 | Monitor數學READY_NOW不代表GPU成功；原生成動態保護、22/124幀完整共存、4槽活躍推理+影片真值，二者無退化、壓力/Swap/Metal實配、24h常駐須另驗；不憑背景HTTP200冒稱。 |
| API/Hermes/UI | 終端HTTP Monitor為正式介面；test_server、test_security、test_parser_think_end_quotes、draft-refresh等 | OpenAI/Anthropic/Responses/MCP工具、stream/nonstream/stop/vision、quoted think-end、4槽metrics一致，Hermes真端到端；不得以未部署desktop代替8080。 |
| Nano IQ3、Vision、DMTP | Nano R1獨立模型路線 | 先精確GGUF metadata, 原生單層/完整文字/圖片、獨立DMTP/multislot能力，32K/64K/128K/256K×1/2/4，公平對照Qwen4 IQ4_XS。以真機、同條件、相同輸出與工具、accepted率、峰值、24小時記錄，不降標。 |

## 下一步及裁決

1. 完成原現役離線回滾快照並核SHA。這不是 live rollback 演練。
2. 僅在獨立工作樹進行 P0 小批次，逐項從相同基線前後測，再做獨立review；需要大重構時保留原branch。
3. Nano R1 只使用現有 ODA權重；不二次下載、不開新服務、不在8080運行、不強行載入不相容權重。先核源碼及配套再傳輸、模型測試。
4. 所有原有功能經獨立防退化、24h及新模型實驗驗收後，提出切換方案由使用者核准。當前既有服務保留；所有新增上游項目 NOT_VERIFIED。

## 12:45 保全完成（本機私有）

17個相關工作樹HEAD/dirty盤點，10個有未提交變更的工作樹各備份 HEAD tracked archive、完整 binary-safe diff、staged/unstaged diff、untracked archive，snapshot前後 status一致；未修改原工作樹，忽略的歷史 build cache 及原本模型權重仍保留在原位置。現役原生engine、controller套件、Vision/Metal套件、profile、production plist、現役轉換pack、state配置、回滾套件較驗SHA/逐檔相同，整個私有保存總7.4GiB。runtime hash manifest SHA256=1c4087c9e69ef0e3981e43fcb345a75c0890ac6094dfc7372b7508d3f18e63e6；worktree inventory SHA256=a7837e22ee7da7a919069f4c038db623e780cdf0142c60aa95b9ab654036290e。未複製原大型模型、未把私有日誌/設定/權重寫入 Git，未做 live restore。實體恢復仍需由使用者另批准，現役 service 未中斷。

Nano R1 真實 ODA header 已確認：IQ3 主檔 40,598,237,632 B、1048 tensors；72 個 F16 只為 3×3 HC 混合矩陣，1296 B payload，upstream Metal GGUF mapping缺type1，需正確局部 FP16 解碼與拒絕不支援的大型type1；Tekken-num3、Pixtral Metal、DMTP5 pack、單slot至多slot與共享KV仍為獨立缺口。現有 SDK 27.2 但 xcrun metal tool 不存在；先 host compile+數值oracle，未編metallib不得稱Metal實測。此項在獨立 Nano 研究線，非本次同步已採用。
