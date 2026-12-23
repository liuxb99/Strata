# R4-03：分階段實驗設計與操作手冊

所有工具在本分支 `docs/research/mac-filebacked-reclaim-r4/tools/`。每一階段都要先有你的同意；E0 是唯讀。

| 階段 | 會改變記憶體狀態嗎 | 內容 | 需要 |
|---|---|---|---|
| E0 | 否 | 逐檔 census、60 s 取樣、Strata `/health` 與 `/metrics` | 可連上 Mac，或由你／Muse 執行 |
| E1 | 極小：只動自建的 2 GiB 控制檔 | 在真機驗證 `mincore` 與 `msync(MS_INVALIDATE)` 的語意 | 你的同意 |
| E2 | 是：丟掉最多 8 GiB 的 C 類快取 | 量 strict free 增量、600 s 回填、Strata 健康 | 你的同意＋時段 |
| E3 | 是：丟到缺口＋2 GiB | 量 36.22 GiB 是否真的通過、能維持多久 | 你的同意＋時段 |
| E4 | 是：真的跑 H3 | 經 Director 租約跑 512×288×22 R77 Pose（沿用 coexistence 文件的驗收） | 另案同意；本輪不做 |

## 準備（一次）

```bash
cd <strata repo>   # 或任何資料夾
git fetch origin research/mac-filebacked-reclaim-r4
git checkout origin/research/mac-filebacked-reclaim-r4 -- docs/research/mac-filebacked-reclaim-r4
cd docs/research/mac-filebacked-reclaim-r4/tools
cp fbr_protect.example.json fbr_protect.json   # 填入 Strata 模型資料夾、H3 模型資料夾、受保護程序名
```

需要：Xcode Command Line Tools（clang、python3）。**不要用 sudo。**

## E0 唯讀診斷

```bash
./fbr_e0_readonly.sh ~/fbr-e0  <放大檔的資料夾1> <資料夾2> ...
# 例：~/models ~/Library/Containers/com.liuliu.draw-things ~/Movies ~/Downloads <H3 checkpoint 資料夾>
```

做了什麼：編譯 `fbr_census`；60 s 取樣；逐一列出「任何程序映射中的檔案」＋「指定資料夾下 ≥1 MiB 的檔案」的快取頁數、dirty 頁數、誰在用；用 `fbr_plan.py` 分類並算缺口。只呼叫 mmap＋mincore，不讀檔案內容、不送訊號、不改設定。

回傳：`E0_SHARE.json`（不含路徑，路徑已雜湊）、`sample_60s.csv`、`strata_before/after.jsonl`、`SHA256SUMS`。`census.jsonl` 含完整路徑，留在 Mac 上。

E0 判讀：

| 項目 | 看哪裡 | 意義 |
|---|---|---|
| C 類候選量 | `plan.candidate_gib` | ≥ `plan.budget_gib` 才值得做 E2／E3 |
| P 類 | `plan.classes.P` | 應約等於 Strata 模型 18.55 GiB＋其他受保護 |
| M 類 | `plan.classes.M` | 被非受保護程序映射，只能走方案 B（擁有者退出） |
| unattributed | `summary.unattributed_gib` | 沒被掃到的快取（系統檔、沒指定的資料夾）；太大就補 `--scan` |
| verdict | `plan.verdict` | `CANDIDATE_POOL_SUFFICIENT_PENDING_MEASURED_TRIAL` 才進 E2 |

## E1 控制檔驗證（同意後）

```bash
FBR_USER_APPROVED=E1 FBR_LEASE=<Director 租約 id 或手動標記> ./fbr_trial.sh E1 ~/fbr-e1
```

PASS 條件：控制檔失效前快取 ≥ 95%、失效後 ≤ 1%；`receipt_E1.jsonl` 的 `strict_free_delta_gib` ≥ 1.8；swapouts 差 0；Strata `/health` 前後皆 200。
PASS 即把 01 §3 的語意從 INFERRED 升為 MEASURED（本機 kernel 版本）。

## E2 部分回收（同意後；建議 Strata 閒置時段）

```bash
FBR_USER_APPROVED=E2 FBR_LEASE=<id> FBR_E2_GIB=8 ./fbr_trial.sh E2 ~/fbr-e2 ~/fbr-e0/plan.tsv
```

PASS：strict free 增量 ≥ 實際失效量的 90%；全程 pressure=1、swapouts 差 0、Strata `/health` 全 200 且中位延遲上升 ≤ 20%。記錄：每 GiB 失效耗時、600 s 內 file-backed 回填速度（GiB/min）。
是否加 `strata_probe.sh --chat`（4 槽各送一個 16 token 短請求，量 TTFT）由你決定，它會用到 Strata。

## E3 達到門檻（同意後）

```bash
FBR_USER_APPROVED=E3 FBR_LEASE=<id> ./fbr_trial.sh E3 ~/fbr-e3 ~/fbr-e0/plan.tsv ~/fbr-e0/plan_summary.json
```

PASS：`E3_threshold.json` 中 `passed_threshold=true` 且 `seconds_held_from_peak ≥ 60`；swapouts 差 0；pressure 最大值 1；Strata 非 200 次數 0。E3 不啟動 H3。

## 中止與回滾

- 工具自動中止：pressure 不是 1、出現任何新 swapout、超過時間上限、達到預算。
- 中止後狀態：已失效的只是 clean 快取，沒有程序被停、沒有設定被改。
- 回滾：不需要。若想把某些檔案暖回快取（例如誤判為冷的影片），對該檔 `cat 檔案 > /dev/null`；`receipt_*.jsonl` 列出每個被失效的檔案與大小。
- 禁止：sudo、purge、SIGKILL、停止受保護程序、改 sysctl、改監控數字。
