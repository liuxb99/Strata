# Vision Queue 正式驗收基準（2026-12-24 19:37 台北）
代碼候選 69e8f305f637e7bf2d9dc25b9148b76639266355；Mac ARM64 actual native SHA865e1bc23cdf9446e42602b87a81e72948f105434ae59ee71113ef7bcd7c99da，官方 metallib 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。單一 IQ3 RO shared，Q4 KV，4×262144，DMTP5，85GiB安全預算原樣。隔離 loopback18182，無第二份Nano，正式R1 8080已恢復，既有LaunchAgent checksum不變，未部署本候選。
## 實機裁決
- 10/10 gate PASS：雙圖4217/STRATA42精確、三文字NANO-1/2/3精確，queue與四槽、直接提前release、queued cancel、active cancel、after cancel圖片及資源安全；82筆metrics最高4 native slots、最低strict Free32.279GiB、pressure1、Swapout零增加。
- 41個原生事件，4個正常影像RID、1個active cancel RID。原生每RID/slot/lease、pid、逐RID序號、monotonic ns；host request/gen與native rid對帳，queued cancellation不創造未存在的native lease。事件檔對外只含測試ID與聚合值，無提示詞或圖檔路徑。兩次獨立維護，不覆蓋首輪PARTIAL。
- RID1: encoder_gpu_fence=2034568556712000 ns，lease_released=2034568556719166 ns（+7.166us），prefill_begin=2034568556722625 ns（lease後3.459us）；RID5 lease_acquired=2034568556991625 ns（lease後0.272459ms），首槽DONE=2034569079822000 ns（第二槽提前522.830375ms）。首槽私有rows3127296 bytes在image row同步消耗後才清除；同時下一張已取得staging。原有2GiB vision budget扣除其他槽已保留的host BF16 rows，atomic bound／RAII、四槽CPU競態測試通過。此為計算帳本，不是實測物理峰值上界。
- 五次lease全部成對解鎖、正常四次rows retain/release byte一致、終態及cancel fence事件完整，serial=true、retainedOK=true、nextEarly=true。GPU錯誤導致未知fence等壓力／異常路徑僅源碼及CPU測試；未冒稱所有硬體故障已真機重現。
- 不重新修改FIFO、request cancellation，新增native編碼完成直接解鎖與私有rows帳本/事件。無新GPU同步。下一階段在獨立分支以相同素材比較GPU softmax、attention fusion、0–3個文字負載。目標448²<1秒與1024²<5秒仍未達成或驗證。
