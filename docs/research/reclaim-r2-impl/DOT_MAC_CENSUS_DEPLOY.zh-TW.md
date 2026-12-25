# Census v2 Mac 實際部署與第一階段驗收（2026-12-25）

候選 cb34bcfb3c322ce52ec8fe4806b6a4b0794ab0fe，原服務 95f497ab4a5e56776419d1e8da0e9b0dd57dc4ed。2026-12-25 15:17 台北使用者明確批准中斷切換。使用獨立 checkout、原模型/引擎/設定不變，僅改前端來源目錄及 PYTHONPATH。正式 8080 已恢復四槽各 262144；驗收模式未啟用。

## 結果
- Python unittest 66/66、Node UI 3/3；Darwin clang -Werror 編譯 census/evict、原生窗口預算 PASS。此非真實回收驗收。
- 原配置及回滾副本逐位元一致 SHA256 426edafb86a95ab81ed8e8675aceba39efbcc131f36acee0e1397608af9ce549；新版正常配置 711f56045b6e9f1b133db6de2925c5e7a5a9e7347599e0245a75540fb8b4d5c2。
- 切換前兩槽推理，依授權中斷。切換完成後 HTTP /slots 四槽，/ 網頁 HTML 含 Count file cache，壓力 1、Swapout 135268382 不變。實際使用兩槽後仍正常。
- A5 真實 POST /mac-memory/census HTTP 200，端到端 12.155560 秒；正確識別兩個 MXFP4 模型分片、Q8 vision projector、DMTP5 四個檔名，擁有者 Strata。
- A5 File-backed 16.098 GiB；觀察到活躍模型駐留 47.347 GiB（其中可包含 Wired，不可相加或直接視為可回收）。系統檔 1478，區域下限 663 檔/69009408 bytes。可見程序 722 中 242 拒絕，openErrors 187，openTimeouts 0，truncatedFiles 0；coverage ratio 3.0824 因 Wired 混入，不能當成超過 100% 的實體覆蓋。未歸因區間 0–16.098 GiB，sampleState UNKNOWN。沒有啟用 owner manifest，仍不能宣稱舊模型可精確安全回收。
- 控制冒煙 POST /mac-memory/reclaim/run HTTP 200 16.103093 秒；CONTROL，CONTROL_NO_RELEASE，programs=0，fileCacheDroppedBytes=0，壓力 1，Swapout 0 增量。T3_60 finalize HTTP 200 final=true verdict=CONTROL。無回收、無資料刪除。
- A6 重啟期間 vm_stat 每秒 17 個樣本：File-backed 16.109–66.470 GiB，Wired 4.657–70.539 GiB，Free 13.781–36.452 GiB。全部壓力 1，Swapout 無增量。最大至最小的相鄰樣本用原 reclaim_verdict 裁決 CLASSIFICATION_SHIFT，分類轉換 58770604032 B，realReleaseBytes=-2633351168 B（實際是佔用增加，非釋放）。因絕對值超過 1 GiB、重載亦不是靜態背景，嚴格 A6 門檻未通過；保留反例，不計入回收成果。

## 未封閉
A1 自建 2 GiB 對照檔與完整 A7/A11 C T C T 仍未實測；目前兩槽工作中，不將生產活動混入有效對照。後續仍需驗收模式、固定私有 4 GiB fixture、每臂獨立確認預算和完整回執、測完恢復正常模式。A8/A9 與長穩 NOT_VERIFIED。此次新功能已上線，尚不能聲稱真正回收了物理記憶體。
