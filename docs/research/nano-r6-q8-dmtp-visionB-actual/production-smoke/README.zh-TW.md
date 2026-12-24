# Nano Q8 合併版正式部署及煙霧測試收據（僅已驗範圍）
**部署已實際完成，production synthetic smoke v2 PASS。** 不是本機研究版未上線的前一份結論。部署由總整合負責人依授權執行，2026-12-24T14:03:24Z啟動、14:04:49Z（22:04:49 Taipei）完成，EXIT0；22:08正式 smoke v2 EXIT0。此次僅追加證據，不再更換程序、不重新測試、不合 main。

部署沿已驗源84ee8fdb5f7c7a422acbbdbc7d65ffdc168d2ef9，binary SHA256 3c0285e9d11b713fec8e85ee83ca38f2e1236761cc392c5ba027f09708c642e9，原 metallib 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。七圖品質 gate 原比較 SHA04b12f9bcbebd221415560d74c9f56ae0864b0dc6ce98ae1c2b8cbd1108152f5，A→combined 7/7回答與1,835,008 F32首token logits位元一致，OCR58/60 QA22/28。正式啟動沿測試同樣 Q8 CPU4 workers／B stage／DMTP Q8 head cohort，4×262144 Q4 KV、85GiB、shared-ro。原服務、原 auth policy、Monitor/Reclaim原生模組不改；部署前已核差異與本人確認核準，回滾備份保留（原 native binary SHA256 e322da114ccb2485b7b19baaa2ccd59d73c34e64c978ab545dc6cf92be31f828），不公布路徑、私有設定、授權憑證或模型。沒有聲稱在本次重新執行實際回滾。

- 正式 smoke v2：固定合成 560×700 工程示意圖 SHA256 1e385c308d3a21bc922916c252da88f547fc8f1b73cb4e49a7a3804a03d75d95；四文字各自客觀真值全4/4完全一致，image正確讀出 horizontal_mm9100、vertical_mm4800（2/2）。Image TTFT13.114028s、wall13.369526s；四文字總112tokens／1.878097s（約59.635tok/s），是本次短煙霧，**不是**正式 sustained throughput benchmark。
- 觀測到四文字已在真slots、peak running5（第四文字之外1個 CPU pending Vision，非五個 GPU文字slot）。Vision事件原生 slot−1 開始→CPU完成→rows retained→lease release→real slot0 handoff→prefill→rows release→decode→DONE stop。Native read-only新log segment共34 cohort events，其中19 reduced dispatch groups；在此精確子集37實際 vs56原 dispatch。不可外推為總加速或mixed-depth。完整 overlap長CPU窗口證據另在研究版受控合併驗收，此短production smoke不替代。
- 55/55 direct Darwin OS採樣 pressure1、Swapout135268382不增，min strict free 24,804,933,632B（約23.10GiB），request drain idle。Metrics 4槽/Q4 KV、shared-ro main+DMTP；Monitor HTTP及原生權重收據正常，Reclaim preview與按鈕可見，**未執行實際回收**。
- 首次 smoke v1 保留 FAIL_OR_PARTIAL：文字4/4，但原非阻塞ledger cache refresh期間25/26可用採樣 pressure1/Swapout原值，1筆 ledger缺失令客戶端安全取消圖片，無完整圖像回答。前後 idle、已知 counters 未變；缺測不當作0或推定系統壓力。v2以直接OS安全採樣並列原API ledger，並未取消服務安全防護；v2無缺測。不得把 v1 改寫 PASS。

收錄原始 smoke-v1-partial.json 及 smoke-v2.json（全部合成，無私有prompt/路徑/憑證，原文件 SHA逐一核對），獨立 offline integrity/客觀真值核對摘要、部署前確認與 quality-gate文字收據。未收錄 config、keys、整份服務log、model、raw logits或回滾腳本。長時間穩定、各槽 near-full256K、混合深度、已運行真業務多圖競爭品質仍需獨立實測；僅已明確通過範圍標記PASS。
