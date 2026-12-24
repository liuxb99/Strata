# Nano R1 Vision 專項候選（2026-12-24）
基底 f32a0c8185cb9831a12135ede268150acfd88c2f。只改既有 managed Nano RID / Pixtral，現役8080不動，保留 IQ3 readonly shared、Q4_0 KV、85 GiB、4×256K、DMTP5、原官方 metallib；沒有載入第二份 Nano。
## 故障實證及源碼
- 18:53:00、18:58:38、18:58:43 原生 ERR shared vision staging is busy；HTTP 400。18:59:46 客戶端 121 秒取消，無輸出。
- 560×700 原生 encode 114.293 秒，N=2000，500 merged+24 break=524 embeds；早期不同負載下 448² 4.862s、1024輸入 48.201s，560² 7.910s、672² 12.264s。114.293s附近原生 GPU trace 存在 RID40/43 長文字活動，精確 GPU/queue 重疊尚未測，不能將速度差都歸於長寬比。
- Metal nc_pixtral_linear.mm 128 output channel tile，每 tile 讀 BF16、轉 FP32、單次 MPS dispatch 同步等待、CPU回拷；nc_pixtral_forward.mm 每16 heads 每128 query tile 兩次MPS fence，中間CPU softmax double sum。源碼靜態估計 560×700 共20720 dispatch/wait（linear5360＋attention15360），CPU softmax 約19.2億 scores，非實測。CUDA nc_mmproj.hpp:190–271 BF16 Tensor Core 完整matrix，:291–336 GPU softmax與QK/AV，不同精度路徑需實測比對。
## 最小修法
- terminal/serve/server.py 在 native slot admission 前以既有 slot_cv 管理 FIFO（單份 Vision），不占等待文字槽；專用 aggregate queue metrics；依既有 deadline/cancel 和 SSE heartbeat。對舊原生協議保守持有到逐RID DONE；新 VSTAGE released 僅在 native 清理影像 spans、最後 image prefill GPU 同步 fence 後解除，其他文字 prefill/decode 可繼續。native 保留 try-lock 作 defensive guard，非 managed API 的直接 protocol 調用並未聲稱 FIFO。
- 每線性 tile 前後檢查 STOP；attention 同步完成後檢查；首尾 image prefill chunk 檢查 STOP。release→ERR/DONE，正常錯誤不誤釋其他RID。Vision 無進度時先走既有逐RID STOP/drain，不直接殺四槽；進度逾時與 queue_wait_timeout 分類不同。無 DONE 的真實引擎失步才走既有 fail-closed recovery。
- VSTAGE 真實編碼進度；stderr 分階段 preprocess/patch, 各層 attention與wall, projector，read/expand/copy/wait/GPU timestamp coverage/softmax。等待與 GPU runtime 是不同口徑。計時尚待GPU實測。
## 候選驗收（非正式部署）
- Mac arm64 原生建置 PASS，版本 0.1.93；bin SHA256 d3b1676016018619932ca3f22910ae2fa5fdb8b4432868a9ff783d68c7c35421，metallib 原官方 SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。
- 既有 bundle host，隔離 loopback / fake stdio 協議，11/11 PASS（Vision FIFO、兩圖＋三文字、等待取消與期限、active STOP、legacy DONE、逐RID silence/STOP、原 nano_rid、dsv41 parallel）。timeout分類補修後專項5/5再次通過。不是實體 GPU；不改原 model/precision/安全閘。兩輪獨立唯讀審查已處理指出的P0，其他重啟/真實GPU等仍待驗。
- actual mmproj 277 tensors F32=65/BF16=212；7個合成 resize 圖 CPU geometry/preprocess/RoPE/negative control PASS：84² N36，448² N1024，560² N1600，560×700與700×560 N2000，672² N2304，1024輸入→1036² N5476。橫直候選 patch相同而 row-break 不同（524 vs 519 embeds），不直接認定padding或形狀為114秒根因。
- 原生 mmproj-only baseline/candidate benchmark 編譯成功（無第二套主模型），只在現役服務空閒且壓力正常、Swapout不增加時執行，業務請求出現正常結束本次自有 benchmark。比較相同輸入 BF16 原始位元。正式 GPU matrix、真實 Vision 2+3text、跨 seed、長穩、OCR品質與端到端 timeout 尚 NOT_VERIFIED；不能宣稱整體PASS，未部署、未改正式主線。
