# R2-04：Director 記憶體帳本、准入、監測、拒絕與回滾規格

基底：`AI-Movies-go` `rd/director2-mac-video-admission-contract@2f094356`。沿用既有 capacity-one `ResourceLeases`、SHA 登錄、`accepted`／`terminal` 收據（`cmd/director-run/native_video_lease.go`），不新增第二套租約。

## 1. 記憶體口徑

| 量 | 來源 | 在帳本中的角色 | 是否可當可用容量 |
|---|---|---|---|
| `Pages free` | `host_statistics64(HOST_VM_INFO64).free_count` | **准入主條件** | 是（唯一） |
| speculative | 同上 | 記錄 | 否 |
| inactive、file-backed（external） | 同上 | 記錄；影子模型（§6） | 否。macOS 會優先回收乾淨 file 頁，但其中含 Strata 未被 wire 的模型頁，回收它們會拖慢 Strata |
| anonymous（internal） | 同上 | 記錄 | 否 |
| wired | 同上 | 記錄 | 否。Strata keep-alive 期間它的全部 Metal 配置都會被 wire（`engine/metal/src/mtl_rt.mm:52–58`） |
| compressor occupied | 同上 | 執行中 veto（增量） | 否 |
| swap used、swapouts | `sysctl vm.swapusage`、`swapouts` | 准入與執行中 veto | 否 |
| pressure level | `kern.memorystatus_vm_pressure_level` | 准入與執行中 veto | — |
| Strata phys_footprint、lifetime max | `proc_pid_rusage(RUSAGE_INFO_V4)` | Strata 上限與成長預留 | — |
| H3 phys_footprint、task ledger peak | mmh3 `host_memory()`、`footprint_peak_bytes()`（`crates/mmh3-metal/src/lib.rs:670`） | H3 階段上限 | — |
| H3 Metal `ALLOCATED` | mmh3 `allocated_bytes()` | `--vram-budget` 帳；只與自己比較 | 否 |
| `currentAllocatedSize`、`recommendedMaxWorkingSetSize`、RSS | Metal、task_info | **不使用於任何公式** | 否 |

一致性檢查（新增）：`free + active + inactive + speculative + throttled + wired + compressor_occupied` 換算成 bytes 後與 `hw.memsize` 的差必須 ≤ 2 GiB；否則視為解析錯誤或過期樣本，`BLOCKED_SAFETY`。這用來抓解析錯誤，不是容量來源。

## 2. 准入（派工前，`Reserve` 之前）

```
G      = 38,890,958,976 B                     # 既有 36.220 GiB；不改
S_warn = 36.65 GiB                             # 使用者暫定 Strata 警戒值
S_now  = Strata ri_phys_footprint
F      = Pages free × page size

admit ⇔  F − max(0, S_warn − S_now) ≥ G
       ∧ S_now ≤ S_warn
       ∧ pressure == 1
       ∧ 最近 60 s swap used、swapouts 都沒有增加
       ∧ Strata /health == 200，且最近 60 s 沒有出現非 200
       ∧ 7836、7859 無 listener（既有）
       ∧ lease 空閒（既有）
       ∧ 一致性檢查通過
       ∧ 所有樣本時間戳 ≤ 2 s
       ∧ 斷路器為 CLOSED（§5）
```

與 R1 相同之處：門檻不降，另外預留 Strata 成長到警戒值的空間（比現行更嚴）。新增：一致性檢查、60 s 健康窗、斷路器。

## 3. 執行中監測

| 層級 | 頻率 | 檢查 | 觸發後 |
|---|---|---|---|
| Director | 每 2 s | 上表所有系統量、Strata footprint、`/health` 延遲；寫 `strata-sample`（原子 rename）到 receipt 目錄 | 只寫樣本與事件；不對任何程序發信號 |
| mmh3 階段邊界 | 既有 4 個＋`after_pose_encode`、`after_controlnet_load` | 既有動態 veto（`src/metal_pose_admission.rs:26–45`）＋`phys_footprint ≤ manifest[stage]`＋`strata-sample` 新鮮且 `S_now ≤ S_warn` | 讓出（§4） |
| mmh3 block 邊界（O6） | 每個 DiT block（`dit.rs:1348, 1430`） | 只讀 `strata-sample`、本程序 footprint、`Pages free`；不做重量級呼叫 | 讓出（§4） |
| 下降斜率（新增） | Director 每 2 s | `ΔF/Δt` 以最近 10 s 線性外推到下一個 block 邊界；若外推值 < 8 GiB（既有 `PROTECTED`），寫 `yield-request` 檔 | mmh3 在下一個 block 邊界讀到即讓出 |

## 4. 讓出與回滾（H3 讓，Strata 不讓）

H3 讓出程序（全部由 mmh3 自己執行，Director 不送 kill）：

1. 在最近的 block／階段邊界停止編碼新工作。
2. `synchronize()`，讓在途 command buffer 完成（不能中斷正在執行的 kernel）。
3. `release_idle()`，確認 Metal `ALLOCATED` 歸零。
4. 寫 `terminal`（`state=failure`、`metal_allocated_bytes=0`），格式不變（`video_receipt.rs`）。
5. 以非零代碼結束。Director 以既有 `ConfirmTerminal` 釋放 fence。

例外：

- mmh3 崩潰或逾時沒有 terminal：沿用既有行為，fence 保持占用、不重放（`native_video_lease.go` 的錯誤路徑）；人工檢查。
- 無論任何情況都**不對 Strata 發信號、不重啟 Strata、不 purge、不調 sysctl**。

## 5. 拒絕代碼與斷路器

| 代碼 | 條件 | 重試 |
|---|---|---|
| `BLOCKED_FREE` | `F − max(0, S_warn − S_now) < G` | 30 s 起、指數退避至 5 min |
| `BLOCKED_STRATA_WARN` | `S_now > S_warn` | 同上；不對 Strata 做任何事 |
| `BLOCKED_PRESSURE` | pressure ≠ 1 | 同上 |
| `BLOCKED_SWAP` | swap used 或 swapouts 增加 | 同上 |
| `BLOCKED_HEALTH` | `/health` 非 200 或延遲超過基準 p99×1.5 | 同上 |
| `BLOCKED_OBSERVE` | 讀不到、找到 0 或 >1 個 Strata、SHA 不符、樣本過期、一致性檢查失敗 | 不自動重試，需人工 |
| `BLOCKED_BREAKER` | 斷路器 OPEN | 等斷路器 |

斷路器：

- **OPEN** 的條件：連續 3 次 H3 讓出；或一次 H3 執行期間 Strata `/health` 出現非 200；或 H3 結束後 10 min 內 Strata footprint 超過 `S_warn`。
- OPEN 時不放行任何 H3，持續寫樣本。
- **HALF_OPEN** 的條件：OPEN 後 30 min，且最近 10 min Strata 健康、footprint ≤ `S_warn`、swap 不增加。HALF_OPEN 只放行 R77-22 尺寸一次；成功則 CLOSED，失敗則回 OPEN。

## 6. 影子模型（只記錄，不影響准入）

為日後的動態門檻（`05` §3）累積證據，每次准入評估同時計算並記錄：

```
H_phase  = mmh3 phase manifest 中最大的階段上限（R2 實作後提供）
D_shadow = H_phase + 8 GiB guard + max(0, S_warn − S_now)
```

`capacity-ledger.jsonl` 記錄 `would_admit_shadow = (F ≥ D_shadow)` 與實際 `admit`。這只用於統計「若改用階段門檻能多放行多少時段」；在使用者另行決定之前不改變准入。

## 7. 與既有程式的對應

| 規格 | 改動位置（Director） | 預設 |
|---|---|---|
| §1 樣本與一致性檢查 | 新檔 `cmd/director-run/native_video_observe_darwin.go`（cgo）；`native_video_ledger.go`（純算術） | `DIRECTOR_NATIVE_VIDEO_LEDGER=1` 才啟用 |
| §2 准入 | 包在既有 `nativeVideoCapacityPreflight()`（`native_video_capacity_darwin.go:15`）之後；未啟用時行為不變 | 同上 |
| §3 Director 取樣、斜率 | `native_video_lease.go` 的 observe 迴圈（目前每 20 ms 查 `accepted`）旁加 2 s 取樣 goroutine | 同上 |
| §4 讓出 | mmh3 端（`06` 的 T-C、T-F） | `MMH3_METAL_PHASE_LEDGER=1` 等 |
| §5 斷路器 | 狀態寫在 receipt 根目錄 `breaker.json`（0600、原子 rename） | 同上 |
