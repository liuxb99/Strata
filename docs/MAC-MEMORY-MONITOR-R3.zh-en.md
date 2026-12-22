# Strata Mac 系統監控 / System Monitor R3

- 入口：寬版側欄「系統監控」，窄版「更多 → 系統監控」。既有命令面板、內容面板及頁面標題一併更新；保留 `#/monitor`、`/monitor` 及既有鍵盤捷徑。這是既有 Strata 頁面，不是新服務。
- 隔離研究版本：`3808d65531cfa57b880e3a8fec6116f6ff00c00e`。Mac 上執行 `npm run typecheck`、`npm run build` 均退出 0（Vite 2.06 秒，含分塊大小提示），`node --test tests/slash-commands.test.mjs` 6/6 通過，並核對中英文標籤與既有路由。完整語系測試維持 FAIL：與基線相同的 232 個缺項（8 語系 × 29 個記憶體帳本標籤），本次沒有新增。
- 尚未部署或啟動桌面程式。現有 Tauri 視窗使用 loopback HTTP，而非受信任的內嵌介面；因此本輪未加入逐程序資料，不由 HTTP/SSE 回傳 PID 或名稱。桌面實際啟動、私有 IPC、逐程序 footprint、H3 實際放行皆 NOT_VERIFIED。

## English

On wide layouts, open **System Monitor** from the sidebar. On narrow layouts, use **More → System Monitor**. The command palette, context panel and existing screen now use the same name; the `#/monitor` route, `/monitor` alias and shortcuts are unchanged.

The isolated Mac build of `3808d65531cfa57b880e3a8fec6116f6ff00c00e` passed TypeScript and Vite (2.06 s, chunk-size warning only). The existing slash-command suite passed 6/6; focused checks confirmed both locales and route bindings. The full locale suite remains FAIL with the same 232 pre-existing missing memory-ledger keys across eight catalogs. Vite receipt SHA-256: `ce2a290f89478c37d7483c8a492e25e7c7d9ce559d34c1f215cd03d304228251`.

This is a research-only change. No desktop launch, deployment, process-list aggregation, HTTP/SSE process disclosure or H3 launch took place. Desktop/private IPC, process footprint and actual H3 admission remain NOT_VERIFIED.
