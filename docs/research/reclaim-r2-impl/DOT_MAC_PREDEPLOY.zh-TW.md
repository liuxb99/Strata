# Mac R2 部署前獨立驗收（2026-12-25）

- 現役已核對為 95f497ab4a5e56776419d1e8da0e9b0dd57dc4ed，tracked worktree clean。候選 3cce2d09bd6fd751304b18e35fb4c9eed638c2b9 是其 5 筆後代，獨立 checkout，原工作樹未動。
- 原候選 macOS unittest：57/57，含三項 ephemeral loopback mock HTTP；系統 Python 無 jinja2，改用既有 Strata venv，沒有新增套件。原本 Linux 的 macOS-only route 也 PASS。
- clang fbr_evict、fbr_census、test_fbr_window：PASS。窗口算術 4KiB/16KiB、末尾、subpage、40GB/8GiB。
- 部署阻斷：budgetBytes 只是總請求範圍，releasePrograms=false 只抑制程式退出；候選 fresh census 仍將所有 C 類寫進 plan.tsv，topCandidates 並非實際執行順序。fixture 缺失／不足／忙碌時選其他檔，不符合本次 M5 只動 fixture 的限制。事後檢查回執不能作事前授權。
- 本地防護候選：既有 API 無新增檔案選擇參數；只有操作者啟動設置 STRATA_FBR_ACCEPTANCE_ONLY=1 時，讀 fbr home 中私有 acceptance-fixture.json；固定 Movies/strata-r2-fixture-<nonce>/r2-fixture-4g.bin、private ownership、4GiB、dev/ino/size/mtime_ns matching。禁止發現掃描、learn/Spotlight；候選只能 exact fixture；_evict_locked 再確認單一 TSV 及身分，無目標不回退。Native recheck 同時拒絕觀察到的 READ-open，不忽略其他程序的唯讀 fd。
- 防護測試 5/5；含較舊其他檔、fixture 缺失／dirty／mapped／替換／重複、錯誤預算、計畫身分不符、manifest 缺失。合計 62/62 unittest；clang -Werror 通過。全是離線／mock，不是 native reclaim PASS。
- 尚未解決：全程序掃描不完備時的安全裁決、owner manifest、R2 census v2（Claude 原候選未改 fbr_census.c / fbr_common.h，無逐檔新分類 UI）、實際 4GiB C T C T、A6、物理量、延遲、正式部署。測試模式不是通用回收政策。原服務仍運作；未核准擴大現役回收範圍、未建立大檔、未刪檔、未重啟。
- 下一步：Claude 獨立審查 fixture-only guard、全程序缺失與 owner fail-closed；再以精確候選安排受控維護，預先保存 rollback，不能使用原未限定範圍的 M5。
