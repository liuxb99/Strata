# R8-1 NT8 原始隔離候選與實機收據（FAIL，非正式部署）
依 072b99e90c13fba8922573d54b2484c7fe5c248d 的後續 R8.1b 計畫與使用者明示要求，保存完整候選歷史及原始實測供 Claude/reviewer 審查。源碼精確保留實際建置提交 c55db3550667396df8696e7bf06d07d56de16cf5（parent f8aaf936，原 X0 9d9acf587，原整合 84ee8fdb），不是將來源重寫成 50d7c0f；50d7c0f 是 R8-0 已發布證據分支。此分支不得進 main 或直接部署。

## 本報告取代早期未實測狀態
23:06–23:11 台北，實際 Apple M5 Max 原生 Metal 三臂，共 4800 個 completed GPU forward 時間回執，每臂每 T 200 次，短前綴位置 0..7、目標 8..15；ctx4096 是配置容量，並非實際 4K prompt。相同槽位，非真正跨槽。
- Official OFF vs Runtime OFF：8 個 sequential fingerprint、16 個 full fingerprint、72 個抽樣 row fingerprint 全相同，僅涵蓋本試驗。
- Runtime OFF P50 ms T1..8：11.631 / 13.400 / 15.122 / 16.800 / 27.074 / 31.559 / 36.103 / 34.283。
- Runtime ON P50 ms：12.440 / 14.470 / 16.861 / 19.379 / 22.295 / 25.223 / 28.034 / 30.876。P95：12.628 / 14.716 / 17.270 / 19.541 / 22.388 / 25.375 / 28.147 / 30.982。
- ON T1 232189 FP32 位元差，max abs 5.24520874e-6；T6..8 row5 max abs 7.62939453e-6。ON T2..4 抽樣 SHA 等於 OFF；不能代替逐列 T1 oracle。所有 ON argmax 差 0、非有限 0、同 T repeat exact；C0/C1/C2 **未通過**，不是 numerical PASS。
- 依當時停止線 T8>30ms 且 T1 不符，parser 停止（orchestrator rc 非零）；原始 ON stdout/stderr 維持完整、ON summary 不存在有意義 JSON（未產生，不以假 summary 補造）。其後不執行第二 pair 或 ON stage-profile。
- 145 次 OS 觀測 pressure1、Swapout 不變，min Free 37.8328 GiB；測試後恢復原現役 combined 8080，未部署 NT8。
- R8.1b 新停止線與 C0–C7 依 072b99e9，舊試驗不得追認達標。E1–E3 及真 cross-slot、長上下文、DMTP、完整模型數值一致性均待新試驗。

## 建置與原始命令
使用 commit c55db355 的 engine/src/nemochonk/pack/metal/build_mac.sh；使用既存官方 metallib 的 SHA 鎖定 host-only build。官方 metallib SHA 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。候選 host binary SHA 409d69494cbfdde48b4f56d44151f4baaa3d03847b86cc049985e5d39d04d712，host source 2c21d6434cf0cc3d12265b322e1a73449e4a69066ad2174562240e8c66315894；runtime shader d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372。無另行上傳 binary、權重或私有啟動設定。

僅可在安全隔離獨占的資源許可下執行；不要直接停止任何服務。以下是原始測量等效命令的占位符版本，既有模型及官方 library 須先核對各 SHA，不下載新權重。

```sh
NC_MAP_RO=1 NC_REPACK=0 NC_TMAX=256 NC_R8_XSV_NT8=0 ENGINE --model EXISTING_MODEL --metallib OFFICIAL_LIB --bench x0-forward-r8 --ctx 4096 --kv q4_0 --no-spec
NC_MAP_RO=1 NC_REPACK=0 NC_TMAX=256 NC_R8_XSV_NT8=0 NC_R8_XSV_MSL_SHA256=d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372 ENGINE --model EXISTING_MODEL --r8-runtime-msl EXACT_SOURCE --bench x0-forward-r8 --ctx 4096 --kv q4_0 --no-spec
# runtime ON：僅改 NC_R8_XSV_NT8=1；歷史結果 FAIL。
```

原始 stdout/stderr、input receipt、result、samples、兩個 OFF summary、三臂退出收據、compiler compare 及恢復收據保存於 evidence/，SHA256SUMS。parse-x0.mjs、compare-r8-1.mjs 為原測量當時版本，保留失敗；新 C0–C7 比較器另行實作，不將舊門檻當現行。
