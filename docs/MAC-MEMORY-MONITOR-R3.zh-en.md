# Strata Mac 系統監控 / System Monitor R3

- 入口：寬版側欄「系統監控」，窄版「更多 → 系統監控」。既有命令面板、內容面板及頁面標題一併更新；保留 `#/monitor`、`/monitor` 及既有鍵盤捷徑。這是既有 Strata 頁面，不是新服務。
- 隔離研究版本：`3808d65531cfa57b880e3a8fec6116f6ff00c00e`。Mac 上執行 `npm run typecheck`、`npm run build` 均退出 0（Vite 2.06 秒，含分塊大小提示），`node --test tests/slash-commands.test.mjs` 6/6 通過，並核對中英文標籤與既有路由。完整語系測試維持 FAIL：與基線相同的 232 個缺項（8 語系 × 29 個記憶體帳本標籤），本次沒有新增。
- 尚未部署或啟動桌面程式。現有 Tauri 視窗使用 loopback HTTP，而非受信任的內嵌介面；因此本輪未加入逐程序資料，不由 HTTP/SSE 回傳 PID 或名稱。桌面實際啟動、私有 IPC、逐程序 footprint、H3 實際放行皆 NOT_VERIFIED。

## English

On wide layouts, open **System Monitor** from the sidebar. On narrow layouts, use **More → System Monitor**. The command palette, context panel and existing screen now use the same name; the `#/monitor` route, `/monitor` alias and shortcuts are unchanged.

The isolated Mac build of `3808d65531cfa57b880e3a8fec6116f6ff00c00e` passed TypeScript and Vite (2.06 s, chunk-size warning only). The existing slash-command suite passed 6/6; focused checks confirmed both locales and route bindings. The full locale suite remains FAIL with the same 232 pre-existing missing memory-ledger keys across eight catalogs. Vite receipt SHA-256: `ce2a290f89478c37d7483c8a492e25e7c7d9ce559d34c1f215cd03d304228251`.

This is a research-only change. No desktop launch, deployment, process-list aggregation, HTTP/SSE process disclosure or H3 launch took place. Desktop/private IPC, process footprint and actual H3 admission remain NOT_VERIFIED.

## 整合候選 / Integrated candidate

- 原生 `vm_stat` 觀測只承認實體頁面帳本；File-backed 是 pageable external 頁的分類，不是已證實可立即回收的容量。Clean、Dirty、Mapped、Active、Inactive、Purgeable 與程序歸屬不能直接相加。缺少完整不重疊的分類證據時，`fileBackedAssessment` 保留全部未分類、已驗證額外容量 0、實際可回收量未知。此 0 是未給准入加分，不是證明沒有可回收頁面。來源：Apple XNU `osfmk/kern/host.c` 的 `external_page_count` 統計。
- 真機自然採樣（2026-12-22 15:09:17–15:09:42 UTC+08:00，6 筆）：strict free 47.866–49.683 GiB；file-backed 11.866–13.208 GiB；首尾變化分別 −1.538 / +1.340 GiB；pressure level 1，Swap 使用量 422.56 MiB、Swapout 零增量，四槽 context 262144、健康 HTTP 200；不是因果實驗，沒有執行 purge、關閉程序或 GPU 工作。原始採樣 SHA-256 `91d34c5c80568b77d8ddb64b0fdb05b2d6db7ccea45efde133ba75991072af87`。
- AI 記憶體管理區已讀取同一份帳本的 file-backed assessment。沒有可信的 Director 回收計畫、授權、受管租約和資源實際釋放回執時，操作保持停用，前後比較未知；36.22 GiB 數字門檻與實際准入分開。無程序身分、任意 PID、shell、清快取或執行控制介面。Strata 自身 footprint 原生遙測尚待正式完整驗收，不以 RSS 或 GPU 數字替代。
- 整合候選 `eb13d72062bab55427354ecd732a16470a85fed5`：Mac 相關原始測試 42 PASS / 0 FAIL / 0 SKIP，型別檢查及 Vite 建置退出 0（2.08 s，分塊大小提示）；完整語系缺項已補齊，未改測試期待值。相關測試日誌 SHA-256 `3770cbe945b2e8f5969ebff447d434f9a01d3deae9b6dd76087b0e1c4701fe3c`。完整產品測試與真正桌面 App 啟動仍未驗證，離線 Tauri 依賴缺失，尚未部署。

Actual Mac observations use native physical pages and conservative classification: a file-backed total is not a guaranteed reclaimable total. No clean/dirty ownership inventory is inferred from overlapping categories. The six natural observations remained above the numerical H3 threshold with normal pressure, unchanged swap-outs and healthy Strata; the observed inverse movement is correlation, not proof of a reclaim mechanism. The UI has an AI memory management panel with certified extra credit zero and actual reclaimable capacity unknown. Director authorization and execute/reclaim are disabled, and no private process identifiers or arbitrary actions are exposed. The integrated focused checks passed 42/42 plus TypeScript and Vite; full product and native desktop launch are not verified. No service was deployed or stopped.
