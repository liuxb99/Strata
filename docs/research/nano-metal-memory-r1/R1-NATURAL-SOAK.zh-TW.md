# Nano R1 自然業務流量 60 筆觀測（2026-12-24）
- 部署核心：96634f1ca923c0de4fb82f92420bf482cedf549d，證據基準 d83b415a1b6ea15f85d80267aa9cbdc7cdd87fae。Q4_0 KV、四槽、單份 IQ3、RO shared 主模型及 DMTP。
- 17:52:25 至 18:51:28 台北，60 筆每分鐘採樣，首末相隔 3543 秒（59分03秒），全 60 筆 metrics 有回應；沒有額外送推理。原始私有採樣 SHA256 5347cc091e33aef4c6cf60f2a740b663fdcd763a3ec87f0f1420c4c92ece870b；同目錄 JSONL 為去敏聚合欄位，無 prompt、圖片、請求身分或路徑。
- 記憶體壓力 60/60 level 1；Swapout pages 135268382 → 135268382（0 新換出）；Swap used 4.6225 → 4.6069 GiB。Free 31.762–36.682 GiB，末筆31.762；128 GiB 帳本守恆 60/60。Wired 和 file-backed 有明顯分類變動，不把二者變化當額外物理容量釋放。
- 四槽 60/60 可用；瞬時 running 0/1/2/3/4 的筆數分別 4/27/23/5/1。觀測最高 tok/s 92.2，非同條件 benchmark。計數 requests 1→34；按 controller done 時戳，區間 33 筆終態，29 stop、4 client cancel、0 error。沒有證明所有請求品質或所有四槽已填滿 256K。
- 裁決：59分自然負載期間可用性及壓力／換出觀測 PASS；不等於24小時穩定或四槽近滿長上下文 PASS。
- 觀測窗結束後 18:53–18:59 另有三次共享 Vision staging busy（HTTP 400）以及約120秒客戶端取消。當時引擎仍在服務；其中一張 560×700 圖對齊後編碼114.293秒。原生 nc_engine.mm:4171 try-lock 全局共享暫存，4296 prefill後釋放；四槽並行文字不是四份圖片編碼。這是獨立現役問題，Vision併發延遲 NOT_PASS，沒有改動模型或防護，不把自然負載觀測當完整功能通過。
- H3 同時運行仍 NOT_VERIFIED；既有 Director 准入及資源條件未通過，不啟動影片。
