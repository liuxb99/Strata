# Nano R1 Mac M5 Max 原生 IQ3 實機驗收（研究分支）

基礎：上游 v0.2.41 (b931c306)，官方 Metal library SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。原官方 binary 在已核對的社群 IQ3 GGUF 真實檔上 exit 1：unsupported gguf dtype 1 for blk.0.hc_attn_mix.weight。最小 host 修復 cfcb9f71c391d4a4cc3feaff416d9c1ddd6d2cdf 保留原 72 個 F16 3x3 HC 矩陣的既有對角語義，不增加 GPU codec；原 metallib 不改、不重新量化。

## 實機
128 GiB Mac Studio M5 Max；4,096 context 冷載 10.18 秒，256K context 熱載約 3 秒。原 GGUF trunk 5.07 GiB、raw experts 32.72 GiB、40 blocks/28 MoE×512，trunk 和 experts 均 0 repacked。2026-12-24 單一原生程序逐個測試，無同時載兩個模型。

| 輸入 tokens | 配置 context | 首 token 秒 | prefill 秒 | 輸出 | 精確 needle |
|---:|---:|---:|---:|---:|---|
| 32 | 262144 | 0.150 | 0.1487 | 64 | arithmetic 正確 391 |
| 32606 | 262144 | 16.898 | 16.8888 | 41 | PASS |
| 65366 | 262144 | 34.365 | 34.3470 | 42 | PASS |
| 130916 | 262144 | 76.009 | 75.9744 | 42 | PASS |
| 261986 | 262144 | 180.295 | 180.224 | 42 | PASS |

四階長輸入以原生 Tekken 編碼固定 synthetic needle，最終答案 NANO-74291 精確相同；不是全面長文理解 benchmark。近滿 256K 測試 wall 184.17s、170樣本、Free 最低10.98GiB、全機 wired 最大52.42GiB、原生後段 physical footprint lifetime peak 採樣13.19GiB，RSS與共享/Metal資源不可相加；pressure=1、Swapout增量0、Swap used保持約4.63GiB。所有程序正常退出。

## DMTP5
同一32 token prompt、262144 context、greedy seed42、64 token：plain 63/0.7766s=81.12 tok/s；官方 DMTP5 pack SHA256 af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a、k1，63/0.5258s=119.82 tok/s（+47.7%）、27/36 草稿接受=75%、64/64 token 位元相同。DMTP原生 512/512 experts 939MiB、draft INT8 KV ring16384/8.1MiB；READY7.294秒含校準，TTFT0.141秒；physical footprint lifetime peak 採樣13.59GiB、Free min8.51GiB、wired max53.80GiB、pressure=1、Swapout 0。單一短題，不推廣為所有請求速度。

## Managed tokenizer / HTTP
原版 managed 明確拒絕 tekken-num3；直接用實際 GGUF 的 tokens/merges/types，既有 NemoChonk rule 對獨立 native C++ encoder 的中英日、Unicode、數字分段及固定亂數 ordinary corpus 133/133 token-ID 一致。只接受確切名稱 tekken-num3，其他未知 tekken 名仍拒絕。修正後原 Tokenizer.from_gguf 133/133 再驗；官方 bundled chat template 32/32 token exact（同低 reasoning effort arithmetic prompt）。既有測試 14項：6 PASS、8 SKIP（外部官方 tokenizer oracle 檔未在隔離目錄）。原生 C++ 實測不冒充缺失的外部 oracle。

現有官方 Strata server，隔離 loopback/offline，實際 HTTP /v1/chat/completions 回覆 391，prompt32/completion64、約82.4tok/s、READY4.12s、正常 SIGTERM 停止。未部署原正式端口。

## 未驗及保全
原 Qwen4 正常停機後，正式 cache-only Reclaim 20檔觀察駐留減少35642081280B，strict Free淨+35644604416B、回收期間Swapout 0；其後原 Qwen4 回滾啟動仍被既有 Swap≤2 GiB safety gate 阻擋（4.64GiB），已如實記錄，原設定/模型/二進位不改。其他受保護程序未停止。暫未切正式主線或端口。Vision: 上游 Metal 明確無原生 Pixtral 接線，不能把 matching mmproj 檔宣稱執行 PASS；多槽真同步、工具呼叫、多題品質、長 DMTP、24h及 H3 共存均未驗。正式發布前須獨立審查及實機防退化。

## 真實 Vision 與多客戶端對照
隔離官方 HTTP /slots 實際只回一槽 n_ctx=262144。2 個與 4 個同時發起的獨立算術短請求皆 HTTP 200、答案 6/6 正確；兩批完成窗口約0.30秒及0.56秒，依次完成，沒有二／四槽真同步證據。此為 single-slot queue 功能 PASS，multi-slot GPU 並行 NOT_SUPPORTED，不能替代原 Qwen4 四槽。

同一服務送入一個本機合成微小圖像，真實 HTTP 400：「engine does not read pictures over its serve line protocol yet」。相符 mmproj 原生 GGUF metadata 實測：architecture clip、projector pixtral、projection 3072、embedding 2048、FFN 6144、30 layers、16 heads、patch 14、merge 2、1540 image；277 tensor（65 F32、212 BF16）。只讀 header，未載 payload 或執行 image encoder。nc_mmproj.hpp 的 GGUF 原生實作依賴 CUDA/cuBLAS；ncx_vision_cpu.cpp 使用 .strata Pack 且 BF16 pack 展開至 FP32，不能直接當作 Mac Metal GGUF Vision、不能全量展開。後續採已有資料格式/張量映射與 Metal 原生有界 BF16 算子，不改模型。

最小可重現：用 cfcb9f71 的 native host code 與原官方 metallib，NC_REPACK=0，原 GGUF；官方 native line protocol --serve --ctx 262144 --no-spec。測試短題用 Tekken encode_chat_v15(user, "", "low") 或已驗證官方 Jinja，送 GEN 64 temperature=0 seed=42 加真實 token IDs。DMTP 使用同樣參數移除 no-spec，明確指定匹配 --spec-pack，--draft-k 1。比較 T token序列及 DONE欄位，不以HTTP狀態代替品質；長輸入需保留結尾目標及真實 tokenizer 計數，勿把 READY 262144 冒稱滿 context。這些命令須在資源安全、未與其他大型模型同併、受控隔離的前提下執行。
