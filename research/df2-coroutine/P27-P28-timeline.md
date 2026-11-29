# P27/P28 GPU 時間軸實測
2026-11-29 20:35–20:37 CST
四路、8K context，兩次各 2048 tokens，暖機另計。
P27: 136.40/138.02 t/s; main 1882, draft 2093; union main 25.358145s, draft 3.560661s, overlap 0s.
P28: 125.55/127.37 t/s; main 2842, draft 2098; union main 28.991406s, draft 4.348384s, overlap 1.734849s.
時間區間包含暖機，不能視為硬體同時執行指令的直接證據。輸出 SHA 8/8 一致。
下一步：減少 pending lane 造成的主運算碎片化，保留批次合併。
正式服務恢復 HTTP 200。
