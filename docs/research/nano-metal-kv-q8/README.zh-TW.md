# Nano Metal Q8_0 KV 候選（2026-12-25）

基準：2f6efd48，MXFP4_MOE，四槽各 262144，Q4_0 DSA KV，Q8 CPU Vision，DMTP5，85 GiB 上限。現役 Metal CLI 原本只接受 fp16/q4_0，CUDA 的原生 Q8_0 不可直接當作 Metal 支援。

本候選沿用既有 Q4 DSA 注意力與 GPU indexer 的路徑，新增 opt-in Q8_0 32 值／34 bytes（FP16 scale + 32 signed bytes）。採 upstream nc_kernels.cu 的 absmax / 127、nearest-even，保留 Metal 原有 FP16 cache boundary。每個 K/V 256 維 row 從 144 bytes 變 272 bytes，indexer FP16、DMTP 及 activation 不變。各槽隔離及原始 FP16/Q4 dispatch 不變。四槽各 256K、8 層 DSA 的 K/V 配置增加 2 GiB（理論，不等於物理駐留量）。

Mac 原生 Metal 小型獨立測試：Q8 寫入 1,115,200 bytes 逐 byte 與 CPU oracle 完全相同；dense/sparse、split/unsplit 共 6 組，max abs 5.96e-8。原 Q4 寫入 590,400 bytes、6 組 attention 同樣通過。壓力 1，Swapout 135268382 前後不變。完整 host build 成功，binary SHA256 7baeea2547260bfe100f64acbc35b57a3958aa474e25a2e0148af43b1d4d0715，既有 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba 不變。

NOT_VERIFIED：真實 MXFP4 模型載入、4×256K 配置、DMTP5、Vision、長上下文與實際品質。不將算子測試冒充服務驗收。原服務未中斷；候選設置／原 plist 本機私有保存，待授權維護並逐項核實。
