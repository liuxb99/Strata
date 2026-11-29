# P31–P36 跨輪事件合併研究
日期：2026-11-29 20:55 CST
技術棧：Mac Studio M5 Max 128GB、C++20、Objective-C++、Metal command buffer completion、CMake/Ninja。
隔離：正式 8080 及子引擎退出，研發獨占 8080，8K context，四路各512 tokens，兩輪。
S2 132.415 t/s；P29 131.90，重疊12.16%；P30 137.47，重疊1.59%；SHA 各8/8。
P31 137.195，main1879/draft2096，重疊0%；P32 126.55，main2868/draft2096，重疊28.38%；P33 127.32，main2679/draft2096，重疊15.23%；SHA 各8/8。
P31–P33 使用初版 binary；P34 起使用多訂閱修復版。時間區間含暖機，不等於硬體指令同時執行。
新增 STRATA_DF2_COALESCE_US，預設關閉。跨輪合併仍使用事件驅動 condition_variable，非完整 coroutine。動態窗口為 pending 數量啟發式。
修復 Metal completion 單訂閱覆蓋問題；編譯通過，真機驗收未完成。
P34–P36 待測完；不部署正式版。CPU等待及GPU記憶體完整量測尚缺。
