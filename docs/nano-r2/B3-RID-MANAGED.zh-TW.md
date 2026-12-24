# Nano B3 多槽 RID server 候選（非正式發布）

沿 B2 57685d79：一個模型 owner + 真正獨立 execution contexts、各自 native command queue/worker，重用原有 prefill/decode/DMTP5 迴圈。非 device row batch。明確 --serve-slots 2|4 --slot-cap-gib G --serve；單槽不改原命令。READY 必須由實際分配且每槽完成 native 啟動後發出，managed 必須驗證 INFO engine=strata-nemochonk-rid-1,model_loads=1,device_row_batch=0 且 READY multi=符合指定槽數；不接受靜默單槽 fallback。重用原 DSV41 RID admission/demux，逐 RID DONE 獨立保存，不把 global last 的資料當作各請求結果。隔離 STOP、錯誤拒絕回 DONE、清除晚到 STOP、拒絕重播、容許在途 RID 發送順序不同、滿槽拒絕、不排隊冒充 native 多槽。

本 B3 text source 單獨不支援 image=/GENI/predict；拒絕而不 silently ignore，A2+Monitor 合併另案，禁止 text-only 替代正式 Vision。原 DMTP5 code 保留、每 Engine 獨立 context/backoff、尚未真機多槽 DMTP5。GPU error 原路徑 exit(5) 終止共同引擎；未知 fence 不得重新使用，formal supervised recovery 尚未驗證。實際多槽 GPU、HTTP、fairness、mixed short/sampled、滿 context、Vision staging 尚待合併及 root 驗收。

- B3 CPU C++ fixture：PASS 真 RID lease、亂序、重播、stale STOP、4 slot、輸入有效性（包含 image/predict拒絕）。源檔 test_nc_slot_rid.cpp。
- B3 既有管理 server CPU line-protocol fixture：PASS 4 RID 同時串流、不同輸出/各自DONE欄、取消後再次使用。不是模型/GPU。完整 DSV41 原 HTTP fixture 在 sandbox localhost bind permission denied（未驗證），非程式 FAIL。未裝新依賴。
- B3 原生 O2 arm64 host link PASS，未啟動 binary；SHA 35b817358eb301b6c0962c54168b0d7f8ea7cb7b40ff5722637442800a2a73b6。

Root 獨立真機 B2 readout（不是 B3 server）：2×32K overlap6/7，4×32K overlap31/42；64K/128K/256K 4 slot overlap25/42、35/42、35/42，4槽短輸出token同32K，單 owner，pressure1/Swapout0。4×256K device_after77,323,517,952B（72.01GiB）、admitted upper86,138,585,088B（80.22GiB）、85GiB explicit cap，最低 strictfree0.069GiB，短輸入不是四路近滿256K。正式增加 DMTP/vision staging需額外可驗記憶體安全閘，不保證低 free 全負載。
