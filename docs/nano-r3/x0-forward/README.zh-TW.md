# R3 X0 真權重同槽量測（2026-12-24）
基準 f32a0c8，隔離 bench commit 2c638750a，原生 Mach-O SHA256 fd7f19d3c8b467cb425d2184b44b3a48b9ab491876e1c8026520578e7688a7d4；官方既有 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。Mac M5 Max，NC_MAP_RO=1、NC_REPACK=0、Q4 KV、4K context、固定同槽短 prefix；兩個程序退出碼 0，不用 H3、Vision、draft、服務或跨槽改造。
- 原始混合 raw 掃描未含私人檔案路徑或模型檔名/權重/token內容，故 raw 可逐 byte 保留並驗原 SHA。獨立審查確認 17 個完整 stderr GPU 行嵌入 stdout 残片，刪取正規式完全匹配的 GPU 行使 stdout 自然接合，沒有猜數字。800/800 ID 與原始 bytes 逆重建 SHA 一致；原嚴格 parser 無修改即通過。profile 4/4。
- 以同 T 200 次取 GPU P50：T1=11.689、T2=13.472、T3=15.215、T4=16.897 ms；T4/T1=1.446 (<1.6)，GPU 每 row 11.689→4.224 ms。這是短上下文同槽多列 target forward，不是四槽服務的 2.77× 實測。
- 獨立一輪 profiler: 每 T GEMV 117 calls，8.388/8.376/8.461/8.814 ms；其他 252 calls，5.759/7.511/9.170/10.714 ms；沒有 GEMM 計數。GPU 使用率／實體 DRAM、全模型有效讀取量／長上下文、跨槽公平性/隔離/吞吐/無損均未驗證。
- 同 T 首尾逐位元相同。T2/3/4 對逐 token T1 基準 bit diff 452888/688158/940176，最大絕對差 5.2452e−6，argmax 差 0；**不認定不同 T bitwise equivalence**。f4758dac Q8 synthetic 非此測項，保留其原驗收。不合 main 或切服務。
- 下次 stdout/stderr 分開寫，exit 正常後 cat 再解析，不靠交錯修復。
重播 CPU only:
```sh
python3 recover.py timing.raw.log.txt /tmp/x0-timing-recovered.log --count 800
python3 recover.py profile.raw.log.txt /tmp/x0-profile-recovered.log --count 4
python3 summarize-x0.py /tmp/x0-timing-recovered.log --profile /tmp/x0-profile-recovered.log --out /tmp/x0.json
```
