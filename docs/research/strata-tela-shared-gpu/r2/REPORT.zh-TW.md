# Strata＋TELA H3 共用記憶體 R2 研究報告（中文）

狀態：**研究與規格；所有節省皆為原始碼推導（SOURCE），未實測（NOT_VERIFIED）**。本輪沒有修改正式程式、沒有部署、沒有中斷 Strata 8080、沒有執行任何 GPU 工作，也沒有引入 Python、PyTorch 或 ComfyUI。36.22 GiB 門檻不變。

基準：Strata R1 `research/strata-tela-shared-gpu@2b40af0`、Strata `main@3531a7c`；mmh3 `h3-speed-project@aee91fa` 及 6 個既有候選分支；Director `AI-Movies-go rd/director2@2f094356`。

## 1. 結論

1. **R1 的 8.7 GiB 估算不成立。** pool 上限 1 GiB 與有界文字塔早已被 Pose 硬閘強制（`src/metal.rs:279–285`），22 幀配方用 `--context` 根本不載入文字塔。相對 Pose 基線，R1 的三項只剩 tiled skip，全解析度約 0.75 GiB。
2. **H3 真正的最大項是 DiT 權重整份常駐，約 19.53 GiB。** `load_dit()` → `load_fitting()` 只要 `--vram-budget 23` 還有空間就整份載入（`dit.rs:271, 289`、`streaming.rs:42`）。
3. **全解析度 Pose 在現行基線下很可能放不進 23 GiB。** 原始碼自己的工作區估算在 1344×768×124 為 21.41 GiB（`dit.rs:539`），再加 19.53 GiB 權重，第一次 forward 很可能配置失敗（INFERRED）。
4. **最有效的三個方案**（依記憶體節省排序）：
   - **O1 DiT 有界串流**：沿用既有 `bounded-dit`／`stream-regions` 候選。權重 19.53 GiB 降到 1–3 個 region（1.08–3.24 GiB），省 **16.3–18.5 GiB**。全解析度一步約 46 s，讀 20.97 GB 只需約 0.46 GB/s 即可藏在計算後面；22 幀會變慢。
   - **O2 FFN 列分塊**：diffusers `enable_forward_chunking` 同型作法；照 mmh3 既有 tiled skip 模式實作。全解析度 FFN 展開 3.98 GiB 降到 0.44 GiB，省 **3.55 GiB**。
   - **O3 取樣階段 pool**：pool 只在取樣時放大並計入 `--vram-budget`，消除每個 block 重新配置數 GiB buffer 的 page fault；不增加峰值，預期變快。
5. 組合後全解析度 Pose 的 S6 峰值預估約 **9–11 GiB**（INFERRED），相對基線「19.53＋活化」大幅下降，執行中被動態 veto 中止的機率也隨之下降。
6. Director 帳本補上：記憶體分類一致性檢查、下降斜率預測、block 級讓出、斷路器、影子模型；Strata 警戒值 36.65 GiB 只會停止放行與讓 H3 讓出，**永不對 Strata 發信號**。
7. Strata R21 的 KV 在啟動時一次配好（5 組共 14.78 GiB），不會隨 context 成長；共存的主要風險是取樣階段 GPU 飽和造成 Strata 延遲上升，以及大量配置時 macOS 回收 Strata 未 wire 的模型頁，兩者都需實機量測。
8. 門檻：`pose_headroom_bytes()` 以 `--vram-budget` 參數化。若實測峰值證實約 10 GiB，預算 12 GiB 時同一公式得到 25.22 GiB。必須先完成 `05` §3.3 的五項證據並經使用者同意；本輪不變。

## 2. 文件

| 檔案 | 內容 |
|---|---|
| `01-R1審查與缺口.md` | R1 獨立審查、11 項缺口、估算更正 |
| `02-H3記憶體生命週期.md` | 階段順序、存活區間圖、立即釋放／等 GPU／可重用／必須保留矩陣、各階段峰值推導 |
| `03-峰值最佳化方案比較.md` | O1–O7 七個方案、排序、組合預估、已排除項 |
| `04-Director准入與回滾規格.md` | 口徑、准入公式、監測、讓出程序、拒絕代碼、斷路器、影子模型 |
| `05-Strata共存與動態門檻.md` | KV 穩定性、各階段對 Strata 的影響、門檻組成與採用條件 |
| `06-R2實作任務與驗收.md` | 整合分支 cherry-pick 結果、T-A–T-I 任務、U／M／R 三層驗收 |

## 3. 需要使用者決定

| 編號 | 決策 |
|---|---|
| D-R2-1 | 是否授權在 `h3-speed-project` 建立整合分支並解衝突（本 session 對該倉庫只有讀取權） |
| D-R2-2 | 是否同意 O3 把 Pose 硬閘「pool 固定 1 GiB」改為「取樣階段以外 1 GiB、取樣階段計入 `--vram-budget`」 |
| D-R2-3 | 實機驗收（T-G）的授權時段 |
| D-R2-4 | R1 的 D8：是否允許驗收期間每 60 s 送一個小 probe 到 8080 |
| D-R2-5 | 日後是否依實測峰值另案重審 `--vram-budget`（與門檻） |
