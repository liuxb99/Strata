# V3 model-free Metal 實機獨立回讀 PASS

測試為自己生成的小型 regular GGUF，SHA256 d5efccb975227e4aa4f10017275fdf21407df85f451fc6f72616f390b67a6fa1；無真實模型、無推理、無服務部署。Exact V3 ctx.o 7ce585e71a543c43c18477657618e9ad4274854768010b6a42a3fd4ec9cb9ba3，fixture binary 21b35bdd93c2124086493454d802a8230fb4f040f57cb26c8f3d4191bc5bda7f；原始源碼 commit a6df3a6b22a93216d49325b874938d2d483228d8。實際 root supervised fixture RC0 PASS，Apple M5 Max 128GiB、macOS27.2.1、Metal4。受保護正式服務未中斷；root 當時確認正式槽 idle 和 Swapout 無增量，這不代表全模型已驗收。

實際保留 stdout/stderr log SHA256 bd83b70e5c88eb52a809315b7e162d41492c1fb27518fdfc0af8e4118d5edc71：
- VM current protection=1 (read-only)，max=5 (read+execute，不含寫入)。
- Mapped GPU 原始 bytes readback PASS：tensor offset 160 B, payload 32768 B, backing registered span 49152 B。
- overlap / OOB / tail / early free 拒絕；copy fallback GPU 回讀相同 bytes。
- GPU fence completed 後 context teardown, held owner release PASS；原始 synthetic file SHA unchanged。

結論：確證本機 Metal driver 能對這份 **自產小型** read-only MAP_SHARED GGUF 建立 no-copy buffer 並以非零 offset 完成 GPU readback；不表示實際 18+ GiB target 映射覆蓋率/實體節省、量化 GEMV/GEMM、長上下文、DFlash、四路、Vision 或正式部署已驗收。不能把 Metal registered span 當成實體 RAM，更不保證任意外部 writer/truncate 安全。下一步同一 V3 executable、同一原始模型/CPU Vision/4×256K/global+SWA Q8_0、draft OFF、suffix0、repack0，唯一開關 GLIMMER_MMAP_WEIGHTS=0/1；先排空並依既有 Director/安全守門執行，逐項檢查原始 model/pin、無 writer、實體 VM、swapout、速度/品質及恢復。
