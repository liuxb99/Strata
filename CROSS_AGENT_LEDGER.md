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
- 2026-11-29 05:0x–05:3x|hermes|window.cpp(R42接收) + evidence/df2_r43/ + docs/research/df2_rounds.md|接收驗證+雙路 A/B 基線|96216ab + 本 commit

## 進行中（R44 掛牌，hermes）
- [hermes R44] evidence/df2_r44/：rgov 放行窗口內無 draft 純淨重跑 ×2 + DF2 輸出文本 diff + cost-table 暖機規範 A/B（先 1 輪暖機不計分再 2 輪計分）
- [hermes R44-fused engine/src/core/verify.cpp + engine/metal/src/engine/window.cpp + engine/src/program/generate.cpp] 融合式 ragged verifier：雙 slot 鏈單次 window dispatch（rows_ 模式 + gdn ragged 0x300/0x400 內核既有能力；per-group 尾事務回寫）。默認 OFF（STRATA_METAL_DUAL_DF2_FUSED=1 opt-in），舊串行路保留 — **R44 PARTIAL：本輪僅 kernel-side 對等複驗（44 PASS/0 FAIL）+ 實作藍圖 evidence/df2_r44/fused-design.md（engine 注入點圖），engine 分支未動工，掛牌續留 R45**
- [hermes R44-test engine/metal/tests/ + tests CMake] fused-vs-serial 逐 token GPU 對等測試（ragged 組合 ≥3 含 1-tok 邊界）— **未建（host-level df2_dual_fused_test 待 engine 分支落地後建；kernel-level 2-group 單 dispatch 對等已由 gdn_parity 複驗）**


- ~~[rdc R42] window.cpp: serial QSA tail transaction integration~~ ✅ Hermes R43 接收驗證 PASS：增量重編譯 5.5s 乾淨、host ctest 4/4、qsa_prefix_tail_test 704 例、GPU parity 5 項全過；已提交 96216ab 並 push

## R43 Hermes 基線輪結果（2026-11-29 05:0x–05:3x，完成）
- 雙路 8K context A/B：普通雙路均值 **80.03** t/s（79.26/80.81，無 draft）vs DF2 雙路均值 **87.12** t/s（70.03/104.22；DFlash2 接受 475/768=61.8%；run1 含 draft cost-table 冷啟動與 swap 風暴 I/O）→ DF2 均值 +8.9%，暖機 run +30%
- 一致性：DF2 兩輪 run 兩路輸出 sha256（reasoning+正文）完全相同；DF2 vs 無 draft 文本 diff 未錄（pass-1 客戶端只 hash 空 content）→ R44 補
- 基線校準：用戶 90.4/77.7 vs 本機 80.03/87.12（8080 生產同駐 wired 46%、8K ctx、暖 cache 條件；如實記，新 mission 基線暫定本機值待 R44 純淨重跑確認）
- 內存：測試引擎 RSS peak 51.1G；系統 swap peak 34.9G（phase 前 1.85G）；普通路徑純淨重跑遭 rgov DENY×3（swap 28.7G>25G、committed 112G、wired 46%）
- 瓶頸 Top3 + R44 候選：docs/research/df2_rounds.md；證據：evidence/df2_r43/summary.json（ctest-host.log、gpu-parity.log、serve/bench/rss/swap 齊）

