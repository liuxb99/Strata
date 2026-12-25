# Nano Metal Q8_0 KV 候選（2026-12-25）

基準：2f6efd48，MXFP4_MOE，四槽各 262144，Q4_0 DSA KV，Q8 CPU Vision，DMTP5，85 GiB 上限。現役 Metal CLI 原本只接受 fp16/q4_0，CUDA 的原生 Q8_0 不可直接當作 Metal 支援。

本候選沿用既有 Q4 DSA 注意力與 GPU indexer 的路徑，新增 opt-in Q8_0 32 值／34 bytes（FP16 scale + 32 signed bytes）。採 upstream nc_kernels.cu 的 absmax / 127、nearest-even，保留 Metal 原有 FP16 cache boundary。每個 K/V 256 維 row 從 144 bytes 變 272 bytes，indexer FP16、DMTP 及 activation 不變。各槽隔離及原始 FP16/Q4 dispatch 不變。四槽各 256K、8 層 DSA 的 K/V 配置增加 2 GiB（理論，不等於物理駐留量）。

Mac 原生 Metal 小型獨立測試：Q8 寫入 1,115,200 bytes 逐 byte 與 CPU oracle 完全相同；dense/sparse、split/unsplit 共 6 組，max abs 5.96e-8。原 Q4 寫入 590,400 bytes、6 組 attention 同樣通過。壓力 1，Swapout 135268382 前後不變。完整 host build 成功，binary SHA256 7baeea2547260bfe100f64acbc35b57a3958aa474e25a2e0148af43b1d4d0715，既有 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba 不變。

NOT_VERIFIED：真實 MXFP4 模型載入、4×256K 配置、DMTP5、Vision、長上下文與實際品質。不將算子測試冒充服務驗收。原服務未中斷；候選設置／原 plist 本機私有保存，待授權維護並逐項核實。

## 真實部署回執（17:47）

經使用者明確授權中斷 8080，原模型正常退出後才啟動 Q8 候選。19.36 秒 READY，21.43 秒完成四路 HTTP 短測。四份並行請求皆 HTTP 200 且答案正確，completion tokens 52/48/49/31。實際原生 DSA format=q8_0、row_bytes=272、indexer=fp16、context=262144，4 slots、單份 MXFP4 權重、DMTP5 與 Vision capability；四槽 spec calibration 有回執。Metal READY 73,283,436,544→75,430,920,192 bytes（68.2505→70.2505 GiB，增加精確 2 GiB）。strict Free 11.1534 GiB、後續 OS available 35,935,698,944 bytes（33.47 GiB）；H3 READY_NOW，28 GiB 預算與8 GiB Swap cap不變。壓力1、Swapout 135268382 未增加。兩 shard 應釋放來源頁回執 resident_after/modified_before/modified_after 均 0。保留原 Q4 服務設定及二進位作回滾。

已實測短請求與正式啟動；256K 是四槽配置證據，不代表四槽滿上下文品質或吞吐驗收。真實 Vision OCR、長上下文、長穩仍 NOT_VERIFIED。
