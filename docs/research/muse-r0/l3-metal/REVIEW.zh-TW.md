# Muse Glimmer R0 L3 — Mac Metal 真正原生支援與編譯
2026-12-27，隔離源碼 local c3d6be884e0e375256fcfba18bf86b74ad0e6cdc，母版官方 v0.2.44 464a7bde8c67caf98a65a971fa8bc9856720941c。此文件分支源碼未變更；現役8080、Qwen4、權重與所有常駐服務不動。GPU/完整推理未試。

## 官方版本和工具
[官方 v0.2.44 發布](https://github.com/Niko1221/Strata/releases/tag/v0.2.44) 明確 Muse 不變。官方 feed https://github.com/Niko1221/Strata/releases/download/v0.2.44/strata-feed.json SHA b657d116fea77605b67358cf10badbcb31df589480b30be5f1157124e29a5564 實際下載核對；只取得引擎 tar 677787B https://github.com/Niko1221/Strata/releases/download/v0.2.42/strata-glimmer-0.1.94-macos-arm64-metal.tar.gz SHA a5bf6f6288b9a21aabf8fc33aca8e5145ebfe369ecfca58c64bdba805942ef4c 相符。Manifest 5f0a1fbde83188fcb5050f30092a8101a1325fd6ee494b7283d8b1818dffc8cb，manifest8本檔 SHA全對；未獨立驗 Ed25519 signature。BUILD source 20026432573c5bef61c1a5fcfaca02d79dc98886。官方 binary 5ce71c051072373aedda03f9d50998eb174792d081399599f0045c417333c407 actual --version=0.1.94，macOS arm64 Metal frameworks。官方 metallib 24a488dfe71799e21d446b7c7fde0586c67484c705fb33fdae062dabc8f7d42d。shader ops/quant + quant common header Git blob 在 release及latest逐位元相同，host main/vision/ctx/engine四項亦相同；見 source pin log。

頂層 engine/CMakeLists:1439–1450 只允許 CUDA 的 glimmer option；正確走 engine/src/glimmer/CMakeLists standalone Apple Metal CXX/ObjCXX 分支。AppleClang21 CMake/Ninja configure PASS。但 xcrun metal/metallib 工具不存在，原生 shader build exit72（保留失敗紀錄）。利用**官方已驗證同源 metallib**及既有 upstream embed_metallib.py 做 build-time header（不引入 Python runtime），直接 clang++ 編譯4個 host unit + frameworks link，PASS，--version=0.1.96 SHA 8221d03277566b9c8a50ad685f1675f313e55e54b4f96abde71dbaf4e8e816f2。不是自行重新編譯 shader，也不是完整 GPU inference PASS。原生 synthetic test executable 同 header 編譯 link PASS SHA b6dd658f07a60942169067b822f7e265dc93e1f6bd13e0f0e2489e81cd70427d，**尚未執行**。不下載權重，沒有 live switch。

## Target GGUF
Host 0.1.96 --info TARGET --kv 無 mmap 僅讀 header/metadata PASS，actual log附。52層、hidden6656、FFN19968、32Q頭2KV頭D128、202048 vocab、1,048,576模型 context；單分片731 tensors 18.74GiB payload。313 F32 0.01、262 Q8_0 7.05、130 Q4_K 9.05、26 Q6_K 2.64。glimmer_gguf.hpp:48–54/150–160、metal/glimmer_metal_engine.mm:385–407 支援 qtype 0/8/12/14 及實際尺寸路徑。原始模型 native GPU parity NOT_VERIFIED。Draft F32+Q8_0，Vision BF16/F32；Vision CPU 路徑（metal engine 701後），真圖未驗。

## 4×256K / KV / Memory
metal engine:318 Q8_0 32 int8 + 2B FP16 scale=34B/block，2×128=256 scalar，因此每層各K,V 272B/token。39 SWA ring4096、13 global（metadata 每四層1 global）；四路262144各留完整 capacity：
- global13×4×262144×544=7,415,529,472B =6.90625GiB
- SWA39×4×4096×544=347,602,944B =0.32373046875GiB
- target KV 7,763,132,416B =7.22998046875GiB，不含模型/workspaces/physical resident。
- Draft 5層8KV×128 FP16×2064 ring×K/V=40.3125MiB 單 draft scratch cache；不是四槽 draft 實作。
- engine:666–674 ample RAM+4槽 auto 是FP16；必須顯式 --kv q8_0 --kv-swa q8_0。CLI global q4/q5/NVFP4 可解析，但 Metal bool 映射至Q8，不能用作真實格式聲稱。elastic 初始 compact, 841–868 擴至需要長度時逐層重新分配+copy。
- engine 405–406 alloc_shared Metal buffer，read_tensor_slice 複製；ctx.mm211 newBufferWithLength Shared，無 no-copy；原讀檔 PROT_READ MAP_PRIVATE glimmer_gguf.hpp:265 非 COW dirty 問題，但 File-backed 原檔+GPU buffer 可有兩份駐留，必須量測，不能冒稱 zero-copy。現役 Qwen4 R1 先例不能直接推定。
- engine:937–1088 >=48GiB activation plus draft or batch 自動 tensor repack，原 Q8/Q6 可能擴成 TILE_Q8_16；初步 baseline GLIMMER_IQ_REPACK=0，保留原始量化且量測，再一變數比對 repack parity/吞吐/記憶體。不可把源碼註解“lossless”當 A/B 驗收。
- native C1–C64 slot admission/runtime batching code:3147–3263，active slot position, per-slot RNG/penalty and forward_batched_decode。只作單 token decode，無 draft propose/verify 或 per-slot draft state，DFlash在solo路徑（2760、2899後）；**四路DFlash並沒有**，不能因 dflash_loaded flag 判啟用。另 glimmer_main.cpp:346 INFO backend hardcoded cuda，Mac UI/Control應修正且 runtime matched 防退化。
- 使用現有 model SHA pinned、先 native synthetic 完整執行，再 1slot Q8 baseline、4×256K（先短實際、長內容測）及逐槽 logits, tokens, KV 隔離、Vision正確性，DFlash單路 A/B，再設計四路；資源 safety gate / maintenance 需要明確授權。

## 未驗證
GPU kernel test runtime、real model load/quality/throughput、DFlash接受率、4槽同時256K／長文工具／Vision/H3共存及物理資源均 NOT_VERIFIED。此階段只建置與原始碼證據，無正式服務變更。
