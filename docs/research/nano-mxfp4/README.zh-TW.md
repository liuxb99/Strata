# Nano GGUF MXFP4 Metal 候選（2026-12-25）

基準 da0f961c3；此批僅權重格式相容性，未將 R8/K1/K2 實驗切換為正式功能。維持 Q4 KV、單份唯讀共享模型、DMTP5、CPU Q8 Vision、4×256K、85 GiB Metal 准入預算。原模型檔不合併、不轉碼。

- 兩分片 44,928,319,200 與 8,454,223,264 bytes，1048 個互異 tensor，56 個 GGML type39 expert tensor。每個 32 值 block 為 1 byte E8M0、16 bytes 低／高 nibble 構成的兩半；不得混用 native .strata codec9。內部 codec46，W1 408 B/row、W2 2176 B/row。
- 分片各自 MAP_SHARED / PROT_READ；按分片建立 Metal buffer chunk。既有 trunk copy 保留。Monitor 加總兩個映射的虛擬 bytes，非實際 resident 或 dirty pages。
- Runtime MSL 須使用 NC_MXFP4_METAL_SOURCE、固定 SHA256、NC_MAP_RO=1、NC_REPACK=0；R8 experimental flags 禁止。舊 metallib 無 codec46，不能單獨運行此模型。未改官方 metallib；原生 GPU runtime 編譯 source 長期需正式工具鏈整合。歷史 R8_RUNTIME_MSL_LOADED 文字僅代表共用編譯路徑，非 R8 合批已啟用。
- 來源 CPU 對照 1,089,536 個 values bitwise exact；原生 Metal 合成 fixture 311,296 值 exact，相關 PSO 可建立。測試 fixture 用 clang++ -std=c++20 -O2 -fobjc-arc test_nc_gguf_mxfp4_metal.mm -framework Foundation -framework Metal 建置，傳入 nc_kernels.metal 路徑。
- Host SHA256 f4eac32cd8cb4753c8b9da599370151fb962b1015002da03c04061ad8a7e822f；MSL SHA256 9acd86651c5196df91a1c772b492e2fdf5a43e815cb72704dfc063043c490196。
- M5 Max：原生 4K smoke 8 prompt tokens、8 generated tokens，load 10.83s、短 decode 48.86 tok/s。這不是正式長輸出 benchmark。
- 4 路 256K 配置 READY，實際 4 個短請求同時 active，44+77+25+68 =214 completion tokens 共 2.747s；4/4 正確。DMTP5 後續含 Vision 合計 81/130 accepted (62.3%)。Vision 812×476 測試圖正確讀出 4217，端到端 13.448s。
- 8080 已以 MXFP4 正式運行，HTTP 200，單題 123+456 正確 579；四槽、模型單份、Q4、DMTP5、Vision、Monitor HTTP 200。READY Metal 76,143,673,344 bytes =70.914 GiB；主權重映射 49.717 GiB，壓力 level1、Swapout 135268382 零增量。2026-12-25T00:59Z 後 smoke strict free 1.325 GiB、File-backed 78.118 GiB；不可將 File-backed 全數宣稱為可回收。H3 共存尚未實測。
- 未驗證：四槽各自近滿 256K、長時間穩定、全面 OCR/工具調用、精度完整跨平台真值、實際 physical ownership、真正跨槽 GPU weight batching、H3 共存。此版不聲稱通過上述項目；不修改 main。
