# Nano R1 — 官方 v0.2.41 基準與上游相容性清單
核查：2026-12-24 12:54 Asia/Taipei；此為研究證據，不是產品驗收。使用者已確認以官方 v0.2.41 為基礎，保留 Fork 正式服務，等待 IQ3 接收與 SHA 核對後才進行隔離實測。

## 凍結基準
- [上游正式 release v0.2.41](https://github.com/Niko1221/Strata/releases/tag/v0.2.41)，上游 main/tag peeled `b931c30634583e5db46bb8ef95433b13d588c249`；tag object `5093a6d53e6080f672561fadfa55f790b116dedd`。
- Fork main `3066cd015288d66ca5580bb559300cd354543b1d`，永久備份 tag STRATA-PRE-UPSTREAM-v1-20261224，分支 backup/pre-upstream-sync-20261224。整合帳本 research/upstream-sync-r1-20261224 @77658aa8；現行 Qwen4/8080 不切換。
- 上游 4 heads：main、ci/intel-0178、hy4-flash-hpc、rel-02261e。另有外部 fork PR [#10138](https://github.com/Niko1221/Strata/pull/10138)，head 2e053c3dcf1224de9e33f34135e08a9252e2a86d，closed/unmerged；不能視為正式 Mac 功能。
- 官方 Nano Metal 0.1.93 archive `strata-nemochonk-0.1.93-macos-arm64-metal.tar.gz` 1,917,944 bytes，SHA256 `a84d8286077541327d713df4436cd7a17225a0beaf4f25bdf2f6642a6ef9cdab`；下載隔離後對照 release digest PASS。
- binary 740272 B SHA256 `88bc49ac1d2e11e9d8766c2bf5aad425e9d2b988e0e02ff77dbfd9a76b027647`；預編譯 nc_kernels.metallib 3480321 B SHA256 `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`；archive BUILD.json component digests 核對 PASS。BUILD.json commit 66fb513b227f 尚不能映射至公開 source commit，發布資產與 tag source 的逐位元對應及 ABI runtime NOT_VERIFIED。不得混用其他版本 metallib。

## 逐項裁決
| 項目 | 上游狀態 | 證據及尚缺 |
|---|---|---|
| IQ3 | PARTIAL | b931 `engine/src/nemochonk/pack/metal/nc_engine.mm:86–101,425–440,894–915` 與 nc_kernels.metal 已有 IQ3_XXS/type18、IQ3_S/type21、直接 GGUF mmap；相關 bd1947fdfd09ebde3c9ba57ef068a552bfff34ad/24d4db8ecf079b919ddeb66cbdcc8b25eb3fd81e。社群 GGUF managed import [#11048](https://github.com/Niko1221/Strata/issues/11048) 尚開放；官方 GSQ-RCO 分發未完成，不能用 .strata 或 Glimmer 成功替代本模型。 |
| F16 小矩陣 | 原始碼 GAP；release runtime NOT_VERIFIED | b931 dtype switch 無 type1，unknown dtype fail closed；實際 ODA GGUF 有72個 3×3 HC mix F16，共1296 bytes。先用原版 binary 重現，不先重寫。既有隔離候選 cfcb9f71（未推送）僅 CPU及 ObjC++ compile 驗證，不代表模型可用。 |
| Tekken-num3 | PARTIAL | 歷史 118729e32c2abbce2ba8b8a924caf3a3250673a4、4d881c26b230e15471bbd21718a2eada7c6c9429 有原生路徑相關修正；但 b931 `terminal/tools/strata_tokenizer.py:174–192` 與 `terminal/serve/test_nemochonk_tokenizer.py:186–190` 明確不認領 tekken-num3，測試要求 UnknownPreTokenizer。需分開驗證 native 與 managed tokenizer，不能聲稱已全解。 |
| Pixtral | PARTIAL / Metal GAP | 上游 37cd3126、69db6d1、dc93621、640da9d、fac63f1 有 CPU/CUDA path；`terminal/serve/nemochonk_kind.py:189–194` Metal 明確移除 --vision/--vision-mode，`nemochonk_family.py:207–212` 無 Metal pictures；[#11042](https://github.com/Niko1221/Strata/pull/11042)、[#11043](https://github.com/Niko1221/Strata/pull/11043) 不是 Metal 驗收。 |
| DMTP5 | PARTIAL | 官方 Metal --spec-pack 與 native kernel 已有；v0.2.35 官方歷史 M5Max128 單路報告 Ultra 73.7→87.1、Compact 78→90.6 tok/s，不是本社群權重實測。ODA 補掃 `.strata` 已找到 Nano DMTP5 候選（見下）；Qwen MTP 不混用。 |
| 注意力、KV、多槽 | PARTIAL | Native DSA/GDP/MQA kernel 存在；官方 Metal PARALLEL_MAX=1，沒有本 Fork 四路或 base INT8 KV 驗收。DMTP INT8 ring 不等於 base KV。#11037/#11038/#10478/#10548 主要 NCX CUDA；[#11238](https://github.com/Niko1221/Strata/issues/11238) 128K CUDA cold prefill，不能推論 Metal。 |
| 記憶體管理 | PARTIAL | ab73e9fe6a4863b8a73b7745bdae727f3dd2f900、8b9c89c034 已有 pack working-set 保護與 tier 需求修正；b931 GGUF 913–914 直接返回，須核對是否使用相同容量規劃，估計 base bytes 不能當作實測。#10643/#10644 對 M1 特定 NaN 修正不是 M5 IQ3 驗收。 |

## 本地現有權重
- 主模型 Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf；40,598,237,632 B；ODA 全檔 SHA256 2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c；GGUFv3 nemochonk, 1048 tensors, 40 blocks, 3072 hidden, 262144 vocab, tokenizer pre=tekken-num3。單一傳輸 RUNNING，Mac SHA NOT_VERIFIED。
- mmproj-NemoChonk-Nano-95B-A7B-BF16.gguf；3,375,478,720 B；SHA256 89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd；雙端全檔 SHA PASS，已移入既有模型目錄。Pixtral clip/mmproj, 277 tensors, projection3072, vis2048, 30 layers。結構匹配不代表 Vision PASS。
- 其餘 Q3_K_XL 不複製；Nano DMTP5 候選已定位，全檔 SHA 及實際配套仍 NOT_VERIFIED。不下載/重重量化/展開全模型。

## 驗收順序（目前均 NOT_VERIFIED，除上述資產及 SHA）
G0 收檔 SHA→G1 官方相同 binary/kernel 隔離 ABI、模型格式、tokenizer；資源條件不足不載入。G2 最小單路文字，再依32K、64K、128K、256K逐級驗收。G3 現有 mmproj Vision，G4 DMTP5 配套才載入，測接受率/速度/一致性。G5 真正 2/4 槽與 int8/shared KV（不能用四進程冒充）；G6 Fork 模組級整合及自有功能防退化，持續保留正式 Qwen4 四槽256K；G7 新版低記憶體 H3 各階段與 Nano 共存、Reclaim R2/Director ownership/schema、動態 admission，128/256GB 分別報告，256GB 未上機就 NOT_VERIFIED；G8 獨立 reviewer、24h及正式切換另行安排。
每一階段保存 SHA、ABI、命令、退出碼及日誌；禁止新權重下載、全量展開、覆蓋原始模型、強制重啟、主線推送或中斷8080。正常壓縮合理 Swap 可以，記憶體壓力/配置失敗/服務退化則停止研究程序。未實測不宣稱 PASS。

## 12:59 ODA 補掃結果
使用者指出 DMTP5 同資料夾，補掃非 GGUF 格式後找到 `Nano-95B-A7B-DMTP5.strata`，1,075,544,064 bytes（1.002 GiB），與官方伴隨資產長度一致。首8 bytes STRATA\\0\\1（hex 5354524154410001），確認非 GGUF；僅檔名、長度、magic 已核實，不能視為雜湊、ABI 或實際配套 PASS。先等原 IQ3 單一傳輸完成，依序全檔 SHA 與格式核對、複製既有 DMTP5 至同 Nano 模型目錄，再驗證真實推理。不下載權重，不影響現役服務。

## 13:37 權重收件及官方 DMTP5 檔案身分
- IQ3：ODA 原始唯一傳輸 exit 0，40,598,237,632 bytes，2386.636 秒，源 unchanged；Mac 全 SHA256 `2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c` 一致，校驗 70.46 秒，原接收 inode/size/mtime 同分區移至既有模型目錄。收件 PASS、推理 NOT_VERIFIED。
- DMTP5：ODA 全 SHA256 `af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a`，1,075,544,064 bytes，校驗 6.431 秒、exit0、源未變。與官方 b931 `terminal/strata_control/nemochonk_family.py:80` 長度及完整 SHA 精確相符。官方檔案身分 PASS；社群 IQ3 + DMTP5 runtime 仍 NOT_VERIFIED。Mac 接收未完成。
- 傳輸期間整機 Swap 及 cumulative Swapout 明顯上升，未證因果。13:37:21 記憶體壓力 level1、Swap used 14109 MiB（較13:35下降）、連續85秒以上 Swapout 無新增、四槽262144 context idle/queue0、HTTP200；磁碟餘69 GiB。僅允許最後1.002 GiB資料傳輸，不是大型模型載入准入證據。保護現役服務。

## 13:40 三檔收齊、官方 ABI 前置驗收
DMTP5 sender exit0，60.945s、ODA 原件不變；Mac 接收 1,075,544,064B，完整 SHA256 af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a 與 ODA/官方一致，同 inode/no overwrite 移入既有模型目錄。IQ3、mmproj、DMTP5 3/3 收件 SHA PASS。不是完整模型推理 PASS。
- 來源 archive 採獨立目錄原樣解包。binary Mach-O arm64、min macOS15.0、build SDK27.3；本機 macOS27.2.1。原 binary/MetalLib SHA 再核對一致。MetalLib format 1.2.9。
- 受限讀權限之下 codesign 初次報 invalid signature，故只以正常唯讀核准環境重新檢查：codesign --verify --strict --verbose=2 exit0，valid on disk、satisfies its Designated Requirement。沒有重新簽章或改 binary。
- 官方原 binary `--help` exit0，strata-nemochonk 0.1.93 (metal)；未載模型。
- 最小本機 Objective-C Metal library-only probe 調用與上游一致的 MTLCreateSystemDefaultDevice/newLibraryWithURL/newFunctionWithName；受限環境無device（exit3）如實記，核准的 native device 測試 exit0：Apple M5 Max，177 functions，nc_dequant_h、nc_dequant_f、nc_mtp_mqa_ring_part_i8、nc_gdp_step、nc_expert_s1 五個符號均 present；currentAllocatedSize 65,536→65,536 bytes。沒有 PSO 編譯、dispatch 或權重配置，不代表 kernel 數值/模型推理功能已驗。
- 13:39–40 pressure1、swap used 14109MiB、swapouts135167578 無新增、8080 四槽262144 idle queue0。短時穩定不等於可安全同時載入額外40GB；此前傳輸期 Swapout 上升需保留證據。G0 PASS；G1 binary/help/signature/library-load 部分 PASS、模型格式與 tokenizer runtime NOT_VERIFIED。G2+維持 NOT_VERIFIED，現役不改。

## 13:50 真實 GGUF 原生 C++ tokenizer 驗收
從 b931 精確 Git blobs 取 `nc_gguf.hpp`、`nc_tekken.hpp`、`nc_tekken_unicode.hpp`，隔離 host-only clang++ C++17 編譯，直接打開已核 SHA 的40.60GB真實 GGUF，未映射/讀取模型張量 payload、未配置 GPU。使用官方 helper 而非重寫 tokenizer。原生 parser metadata open PASS：architecture nemochonk，pre=tekken-num3，1048 tensors，F32 518、F16 72、Q8 394、IQ3_XXS 56、IQ3_S 8。F16 原始 shape [3,3,1,1]（72筆，每18B，總1296B），HC mix 例如 blk.39.hc_ffn_mix.weight。注意：此 CPU reader 對64筆IQ3 descriptor nbytes=0，不能據此宣稱完整張量幾何已驗；Metal loader 有另外的 IQ3 幾何實作。
`TekkenTokenizer::load_from_gguf` 實測 vocab262144, special1000；6個 encode_plain→decode byte-exact PASS、直接執行 exit0、量測一輪0.32秒。初次 time -l 因沙箱 sysctl 拒絕而退出1，非 tokenizer FAIL；直接執行 exit0如實記。英文、長數字、繁中、日文、混合數字及控制字元；精確 token IDs：
- Hello world!: 21424,7451,1033
- 20261224123456: 1806,21928,20590,9768,17635.
完整 native / managed / 獨立參考逐 ID parity NOT_VERIFIED；native smoke PASS 不等同 managed 支援。b931 Metal CLI 服務輸入 token ID；terminal/serve/server.py:12012 捕獲 UnknownPreTokenizer，test_nemochonk_tokenizer.py:188–190 明確拒 tekken-num3。不能直接改 alias 掩蓋分詞差異。後續用既有可驗證同模型參考 tokenizer 對齊，不下載權重。
13:48:54 Mac pressure1，Swap12394.62MiB、free約17.2GiB、swapouts135207905（較13:40增加40,327頁），Strata 4槽262144 正在 generating。未證額外95B記憶體安全，原生模型載入仍 NOT_VERIFIED，現役不動。CPU metadata smoke 完成後 swapout 無新增。

## 14:07 獨立 tokenizer oracle 與資源檢查
現有 Homebrew llama-tokenize 1.0.0 build12359 commit b1b770d90；官方同 commit `tools/tokenize/tokenize.cpp` 明示 `model_params.vocab_only=true`。只做離線 CPU vocabulary 驗證（--offline -ngl 0 -t1 --no-bos --no-parse-special --ids），讀同一 IQ3 來源的長數字測試，exit1，`unknown model architecture: 'nemochonk'`。未配置完整權重，未開推理，未用其他架構 override 冒充 oracle。此版本不能作獨立 Nano token-ID 真值，現存 native 6/6 roundtrip 不提升為完整 parity；等既有同模型權威 tokenizer 或可用官方新版。
14:06:48 Mac pressure1，Swap10104.56MiB（較13:40下降），Free 約3.30GiB、File-backed 約57.06GiB（不可全當可回收），swapouts135245297（較13:48再增加37,392頁），Strata 4×262144 正在 generating、queue0、原 PID 保持。原版95B載入未准入；正式服務及正在進行工作不得中斷。上游 main b931 未變。

## 14:36 現役 Reclaim 實測及新發現的預算粒度缺口
Strata 四槽 262144 idle、pressure1、Swap10104.56MiB，原生正式 /mac-memory/reclaim/plan 回HTTP200：18個 clean-unused candidate 56,600,772,608B、保護20,646,981,533B、使用中2,045,478,174B、未歸因5,020,816,769B。只經既有本機授權/原生plan ID進行一個8 GiB有界請求（budgetBytes=8,589,934,592），執行前再次確認idle/pressure1。receipt stop=BUDGET_REACHED，2 files invalidated，0 skipped，aborted=false。實際 file mapping residency drop=40,598,634,496B；獨立 strict free 1,060,241,408→41,655,238,656B，淨增加40,594,997,248B（37.81 GiB），Swapout delta=0，Swap used不變，四槽正常。沒有重啟、沒有終止程序、沒有刪除權重。收據兩個檔案：小 NVFP4 H3 權重快取393216B，以及 Nano IQ3 GGUF 40,598,241,280B（頁面對齊 residency，不是原始檔長度）。原三份模型檔存在/長度不變，勿重hash只為讀回快取。

**新缺陷：** Reclaim budget 並非嚴格上界，請求8GiB卻完整逐檔 invalidation ~37.81GiB。source Fork main 3066cd `terminal/serve/fbr/fbr_evict.c:35–50,82,100–117`：budget只在下一個 file 迴圈前檢查，`pass(... invalidate=1)` 內對整個檔逐1GiB窗口做 MS_INVALIDATE，pressure/swapouts也僅在file後檢查。需獨立候選增量修正 window-level 剩餘預算、實測 residency delta，以及逐窗口安全檢查；不修改現役，不把budget overshoot宣稱完全 PASS。此輪 Reclaim 真實回收 PASS；預算準確性 FAIL。大量空閒來自 Nano 自己的 clean weight file cache，重新載入會再次使用該容量；Free 38.79 GiB、Swap仍9.87GiB未證全95B與 4槽共存，正式推理保持 NOT_VERIFIED。
