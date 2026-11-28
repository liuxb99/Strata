# DF2 Mission 回合記錄（每輪一列）

|輪次|日期時間|目標|編譯|測試結果|有效 t/s 普通→DF2|記憶體峰值+swap peak|commit SHA|判定|
|---|---|---|---|---|---|---|---|---|
|R43|2026-11-29 05:09–05:32 CST|接收驗證 R42 + 全量 ctest + 雙路基線 A/B + 瓶頸分析|PASS：window.cpp(+qsa_prefix_tail.hpp 引用) 增量重編譯 5.5s 乾淨（build-metal-native）|host ctest 4/4 PASS；qsa_prefix_tail_test 704 例 PASS；GPU parity gdn/qsa_q4/qsa/qsa_prompt/gdn_prompt 全 PASS（evidence/df2_r43/gpu-parity.log）|普通雙路 80.03（79.26/80.81，無 draft；於 pass-1 server 拒載 drafter 時測得，引擎狀態等同無 draft）→ DF2 雙路 87.12（70.03/104.22；draft 接受 475/768=61.8%；run1 含 cost-table 冷啟動+swap 風暴 I/O）|測試引擎 RSS 峰值 51.1G；系統 swap peak 34.9G（DF2 phase 前僅 1.85G，phase 中暴增；普通路重跑遭 rgov DENY×3：swap 28.7G>25G、committed 112G、wired 46%）|96216ab（R42 接收）+本列 commit|PARTIAL：DF2 均值 +8.9% > 普通、暖機 run 104.2（+30%）；但 A/B 文本一致性未錄（pass-1 客戶端只 hash 空 content）、普通路 rgov 封擋、新基線定 80.03/87.12（用戶 90.4/77.7 因 8080 同駐+8K 條件偏差如實記）|

## R43 瓶頸分析（Top3，皆有證據）

1. **Verifier 仍是 slot 串行，非融合**：serve 日誌明載「batch windows of up to 2 sequences, run slot by slot in the Metal window」；verify.cpp `run_serial_slot_prefix`（R2 架構）逐 slot 跑 window。GPU 每輪只能喂一個 slot 的 rows，另一半 SM 空轉＋每輪跨 slot 邊界同步。Mission 紅線 (3)「ragged 融合 Verifier」未達成——這是 t/s 上限的第一瓶頸。
2. **draft 走「剩餘 row」模型產生氣泡**：generate.cpp 註解明載 Metal DF2「window 只在 active slots 留下的 spare rows 內放 proposal；沒有 spare row 的輪不做 drafter；已提交 row 在 host 等待、spare row 回來才 replay」。2 個全活 slot + spec 4 時 spare rows 稀少 → drafter 常常整輪休眠、host 等待+replay 插入 serialization point；外加 draft-costs 表冷啟動（無 .costs 檔，前 16 輪自學）→ run1 70.03 vs run2 104.22 的落差主因。
3. **drafter 接受率/開銷平衡尚未證明淨增益穩定**：接受率 61.8%（475/768），每輪期望 1+4×0.618≈3.47 tokens，但每輪成本 = drafter window + verifier window 串行 ×2 slot，加上 R42 每輪 per-layer tail capture（TAIL_B=1KB×層數，讀回 GPU buffer 隱含同步點——數值小但為每輪 readback，待 profile 確認）。若融合 verifier 落地，同一輪可併兩個 slot 的 ragged rows，預期直接逼近 run2 的 104+。

### 下一輪（R44）候選
- **A（首選）**：rgov 放行窗口內補跑：無 draft 純淨重跑 ×2 + 與 DF2 輸出文本 diff（sha256 對照，補一致性證據）+ 開 draft-costs 表暖機後再測 DF2 ×2（排除冷啟動方差）。
- **B**：融合式 verifier 設計稿：2 slot ragged rows 單 dispatch（rinfo_ 已有 per-row slot/cell/history 元資料，window.cpp rows_ 路徑是既有雛形），host 端 ragged 候補序列融合 + 獨立 accept 前綴提交路徑設計文件。
- C：tail capture 的 profile（STRATA_VERIFY_PROFILE 已有 per-round ms，抽 DF2 雙路 round 分解 drafter/verify/capture）。

## R44（2026-11-29，PARTIAL — 時限切帳）
- 主攻融合 verifier（紅線 3）本輪實績：kernel-side ragged 單次 dispatch 多組（雙 slot=2 groups，grid[1]=groups，0x300 驗 / 0x400 keep 前綴提交）對等複驗於 HEAD 全綠——gdn_parity / gdn_prompt_parity / qsa_parity / qsa_q4_parity / qsa_prompt_parity 五項 EXIT=0、44 PASS / 0 FAIL（evidence/df2_r44/gpu-parity-head.log，lease df2-r44 已釋放）；host ctest 4/4 綠（ctest-r44.log）。
- 關鍵事實（直接核實，修正先前轉述错误：window.cpp 無 'a.commit=2u' 代碼）：ragged 模式為 gdn_step#rows 內 **runtime** a.commit==0x300/0x400 切換（gdn.metal:79,103），qsa/ple/mrope 皆已有 #chain_rows 入口；engine layer() 從未派發這些變體 → 內核超前 engine，融合 = 純 host 管線工程。實作藍圖與注入點圖：evidence/df2_r44/fused-design.md（rows_group_ 模式、群表 ri[8+4y]、單 verify dispatch + 單 0x400 keep 提交 dispatch、per-slot hp/pend_fold 互鎖放寬、wcache key 擴充、tail/PLE host 鏡像）。
- 驗收三條件：(a) 內核層單 dispatch 已有實測證據，engine 串行路未被取代；(b) host-level fused-vs-serial 逐 token 對等測試未建；(c) 暖機 A/B 三數未測（普通路徑純淨重跑續被 rgov swap>25G 硬閘擋，R43 DENIED×3 態勢未變）。三條件未全中 → **PARTIAL 如實標**，默認開關維持 OFF。
- R43 欠帳（DF2 vs 無 draft 文本一致性）：本輪未補（同上閘 + 超時），recipe 已定（ab_phase.sh 閘門已修 + 暖機規範入 fused-design.md）。
- 下一輪（R45）候選：① run_slot_prefix_groups + layer() rows_group_ 分支按藍圖實作（內核零改）② df2_dual_fused_test（ragged ≥3 組合含 1-tok 邊界，串行 vs 融合逐 token）③ (a) dispatch 計數日誌 + (c) 暖機 A/B 三數（領 lease 後測）④ 文本一致性補帳 ⑤ 默認開啟決策。
