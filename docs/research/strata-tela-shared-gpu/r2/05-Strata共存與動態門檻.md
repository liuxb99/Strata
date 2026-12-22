# R2-05：Strata 四路 256K 共存評估與較精確門檻研究

## 1. R21 Strata 的記憶體穩定性

### 1.1 KV 是預先配置、大小固定

- `Window::init` 依 `MAXC = max(4096, (max_cells+64)/4×4+64)` 一次配置所有 QSA 層的 INT8 K/V、scale、indexer 與 GDN 狀態（`engine/metal/src/engine/window.cpp:996, 1018, 1104–1130`）。`--batch 4` 時共 `NSET = 5` 組：第 0 組是主 session，第 1–4 組是 slot（`:507`、`slots_init()` `:2601` 起）。
- q4_lite 幾何（40 層、10 個 QSA 層、kv_heads 2、head_dim 256）下每組 2.956 GiB、5 組 **14.78 GiB**（SOURCE，見 R1 `01-研究報告.md` §5.1）。
- context 填滿不會讓 KV 再配置：容量在啟動時就以 262,144 cells 配好。所以 **KV 本身不是 footprint 成長來源**。

### 1.2 實測波動

R21 候選同一程序 120 個 1 分鐘樣本（main `METAL-MEMORY-R21-SUSTAINED.zh-en.md`，MEASURED）：

| 量 | 值 |
|---|---|
| footprint min／median／max | 31.575／32.940／34.653 GiB（波動 3.08 GiB） |
| swap used | 1.123 GiB，整段不變 |
| swapins／swapouts 增量 | 0／0 |
| 四個 slot 同時忙碌的樣本數 | 9 |

3.08 GiB 的波動來源未拆解（可能是 conversation snapshot／spill 的 host 記憶體、prompt cache、Metal driver），NOT_VERIFIED。暫定警戒值 36.65 GiB＝觀測最大值＋2 GiB。

### 1.3 警戒值的處置（使用者要求：不得強制終止 Strata）

| 情況 | Director 動作 | 對 Strata |
|---|---|---|
| `S_now > 36.65 GiB`，沒有 H3 在跑 | 停止放行新 H3（`BLOCKED_STRATA_WARN`） | 無 |
| `S_now > 36.65 GiB`，H3 正在跑 | 寫 `strata-sample`；H3 在下一個 block 邊界讓出 | 無 |
| H3 結束後 10 min 內仍 > 36.65 GiB | 斷路器 OPEN | 無 |

## 2. H3 各階段對 Strata 的影響

| H3 階段 | GPU 負載 | 記憶體壓力來源 | 對 Strata 吞吐／延遲 | 對 Swap／KV | 依據 |
|---|---|---|---|---|---|
| S2 文字（若不用 `--context`） | 中（逐層） | TE region＋活化；25.3 GB 讀檔走 `F_NOCACHE`，不塞 page cache | 中度搶 GPU | 低 | `direct_file.rs:63–73` |
| S3 Pose 編碼 | 高、短 | RGB 2×1.43 GiB（Full-124） | 短時間搶 GPU | 低–中 | `02` §4 |
| S5 DiT 載入（常駐） | 低 | 一次配置 19.53 GiB；**對 strict free 的衝擊最大、最快** | 低 | **高**：短時間內大量配置會讓 macOS 回收 Strata 未 wire 的模型 file 頁，Strata 下一次 prefill 可能變慢 | `dit.rs:271` |
| S5 DiT 載入（有界，O1） | 低 | 1–3 個 region | 低 | 低 | `stream-regions` 分支 |
| S6 取樣 | **飽和**（phase3 R06：gpu_busy 100%，MEASURED） | 活化（Full-124 數 GiB） | **高**：Strata decode 與 H3 共用 GPU；幅度 NOT_VERIFIED | 中（看活化大小） | h3-speed-project `7fb7659` commit 訊息 |
| S7 解碼＋VT | VAE 高；VT 在獨立媒體引擎 | decoder＋chunk 330 MiB | 中 | 低 | `MEMORY_BUDGET.md` §1.3 |

KV 穩定性：Strata 的 KV 是 `storageModeShared` 的匿名 Metal buffer。忙碌與最後一次 commit 後 120 s 內由 keep-alive 保持 wired；keep-alive 在 pressure > 1 時自動停（`mtl_rt.mm:147, 175`）。所以在 Strata 閒置超過 120 s、且 H3 把系統推到壓力時，閒置 slot 的 KV 頁才可能被壓縮。准入要求 pressure=1、guard 8 GiB、compressor 增量 ≤256 MiB，正是為了讓這種情況不發生；驗收以 compressor 與 Strata TTFT 兩者共同判定（`06` G6）。H3 是另一個程序，不可能寫壞 Strata 的 KV 內容。

## 3. 較精確門檻的研究（不降低 36.22 GiB）

### 3.1 門檻的組成

`pose_headroom_bytes(23, 4,531,220,608)`（`src/metal.rs:307`）＝

| 項 | 值 | 原始用意 | R2 之後可否改用實測 |
|---|---:|---|---|
| `--vram-budget` | 23 GiB | R81 隔離上限 | 可：O1＋O2 後由 phase ledger 實測峰值取代 |
| ControlNet 整檔 | 4.22 GiB | mmap／I/O 緩衝保守計帳 | 可：實際以 `F_NOCACHE` 逐 block 讀入，常駐上限是 `pose-block-budget-mib`（≤1.5 GiB） |
| pool | 1 GiB | 基線 pool 上限 | 可：O3 後 pool 計入預算，不需另列 |
| guard | 8 GiB | 實體餘裕 | 保留 |

`pose_headroom_bytes` 本來就以 `--vram-budget` 參數化：預算降到 12 GiB 時，同一公式得到 25.22 GiB。換句話說，**門檻能否降低完全取決於實測峰值**，程式不需要新的門檻機制。

### 3.2 動態（階段）預算

```
D = max_stage( measured_peak[stage] × 1.2 ) + 8 GiB + max(0, S_warn − S_now)
admit_dynamic ⇔ F ≥ max(G, D)      # 在使用者決定前，max() 讓 G 永遠生效
```

### 3.3 採用前必須具備的證據

1. O1、O2 落地，phase ledger 在 R77-22 與 Full-124 各 ≥10 次實測，每個階段的峰值分布（中位數、p95、最大）。
2. 對抗負載：H3 執行期間 Strata 四個 slot 同時長 context 工作至少 3 次；其中 Strata footprint、TTFT、swap、compressor 全部通過 `06` G6。
3. O6 block 級讓出實測：從觸發到 `metal_allocated_bytes=0` 的時間分布。
4. 影子模型（`04` §6）累積 ≥7 天的 `would_admit_shadow` 統計。
5. 使用者明確同意新的 `--vram-budget` 數值（D6）。

在以上全部完成前，`G = 38,890,958,976 B` 維持不變。
