# CROSS_AGENT_LEDGER — Strata DF2 共享工作樹協作登記簿

工作樹：/Users/cyliu99/AI/Strata-metal-multislot-df2（分支 feature/metal-multislot-dflash2）
協作者：Hermes（Nous 代理，異步子代理執行）× ChatGPT（經 RDC 在此工作樹直接開發）

## 規則（雙方必須遵守）
1. 任何編輯/重構前：先看本檔「進行中」與「近期改動」，再 `git status`；編輯後在此登記。
2. 檔案區域默認歸屬（對方要動請先在進行中掛牌，勿 silently 互踩）：
   - Hermes 區：engine/tests/（dual_accept_test、gdn_parity transaction、nf_row_contract_test、CMake 測試註冊）、docs/research/df2_r1*、df2_r2*、launcher 的 dflash2 opt-in 開關、evidence 彙總腳本
   - RDC 區：engine/metal/src（window.cpp、dflash2.inc）、verify.cpp/generate.cpp 核心、GDN row kernel、drafting/dispatch 路徑
   - 重疊熱點（現行雙方都動過，改前必掛牌）：window.cpp、verify.cpp、tests/CMakeLists.txt
3. commit 前 `git status` 複核，只 add 自己的檔案清單；絕不 revert/reformat 他人改動；不 rebase 他人 commit；不合併 main；不 force push。
4. 遠端慣例：origin=liuxb99/Strata（可推），upstream=Niko1221/Strata（唯讀）。GPU 大模型載入必先 `bash ~/tools/gpu_token.sh acquire <id> <ttl_min>`，跑完 `release`（同一時間只准一套大型模型）。
5. 所有 PASS 必須附真機證據（log/evidence 檔路徑）；未跑的測試如實標 GPU_HELD/NOT_TESTED。

## 基線（用戶提供，窗口內 A/B 必須復現同機同素材）
- 普通雙路（batch）：90.4 t/s
- 現行雙路 DF2：77.7 t/s → 目標：實質超越 90.4，朝 2× 努力

## 進行中（掛牌區，完成即劃掉）
- [hermes R3-prep] engine/tests/dual_accept_test.cpp + tests CMake 註冊（編譯；執行留窗口子代理）
- [hermes window] evidence/df2_r3_window/：gdn_parity transaction、dual_accept、雙路 A/B（窗口 04:45–07:45）
- [rdc] 接續 R35：不同長度 GDN 獨立前綴提交（3bb5544 已落地？驗收矩陣待補）；Q4 Attention 多序列融合；融合式 Metal Verifier

## 近期改動記錄（時間|agent|檔案|intent|commit）
- 2026-11-29 04:1x|rdc|window.cpp 等|ragged grouped GDN 驗收+提交|5c4f9b4, 3bb5544
- 2026-11-29 04:3x|hermes|（本檔建立）|協作登記簿初始化|pending
- 2026-11-29 02:0x–04:2x|hermes|nonfinite_rows.hpp/window.cpp(activate 互鎖)/gdn_parity transaction/df2_r2_state.md|WATCH-1/2+雙路隔離|056c106, 1c4820e, 982a835
- 2026-11-28 22:0x–00:0x|hermes|df2_r1_state_ownership.md + matrix.json|R1 擁有權矩陣|c59dd7b

- [rdc R42] window.cpp: serial QSA tail transaction integration; compile only, no GPU.
