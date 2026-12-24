# Nano R1：真實權重清單、最小原生適配與共存驗收

2026-12-24，研究分支，不部署到8080。

## 身份及實際來源取證

基準 fork main `3066cd015288d66ca5580bb559300cd354543b1d`；upstream `b931c30634583e5db46bb8ef95433b13d588c249`。上游同步保全帳本見 `research/upstream-sync-r1-20261224` @ `77658aa8c0f3e8cd27df9b005558d09af71525e1`。現役Qwen4/H3、四路256K、INT8 KV、Reclaim/Monitor 不動。

以下兩檔在 ODA 實際讀取 header 與完整 SHA256，前後檔長及mtime未改，同一低優先序串行讀取、無新GPU作業。檔案不提交Git，不重新下載。

| 檔案 | 實際 bytes | SHA256 | 裁決 |
|---|---:|---|---|
| Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf | 40,598,237,632 | 2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c | 完整單檔、header/offset PASS；full native load NOT_VERIFIED |
| mmproj-NemoChonk-Nano-95B-A7B-BF16.gguf | 3,375,478,720 | 89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd | header PASS；投影維度匹配，實際模型配套推論未驗 |
| Q3_K_XL（兩分片） | 44,532,706,016 + 998,037,152 | 未算全檔 | 同架構其他量化，不重複傳輸 |
| Nano DMTP/MTP | — | — | ODA掃描尚無匹配Nano DMTP/draft/nextn權重；另外3份Qwen MTP不相容，禁止混搭 |

GGUFv3 nemochonk，1048 tensors，57 metadata；40 blocks，embedding 3072，context 1048576，vocab 262144，tekken-num3，512 experts/top10、一shared、latent768、SSM1536、HC3。主檔無嵌入 MTP/nextn/draft tensor。mmproj clip/mmproj, Pixtral；projection_dim3072, vision embed2048，30層16 heads，277 tensors（65 F32、212 BF16），維度匹配不等於已完成視覺推論。

全 1048 描述符實測 offset span 對齊，0 mismatch。F16 是72個3×3 HC mixing權重，40 attn＋32 FFN，1296 B payload（2304 B 對齊span）；不是大型F16權重。完整descriptor證據已另存使用者私有Library；不提交實際權重或私人檔案路徑。

| GGUF type id | count | payload bytes |
|---:|---:|---:|
| 0 | 518 | 186605596 |
| 8 | 394 | 5260836864 |
| 1 | 72 | 1296 |
| 21 | 8 | 5536481280 |
| 18 | 56 | 29595046656 |

傳輸先mmproj、核對Mac SHA再IQ3，不複製其他量化，不覆寫同名不同hash，不新開服務；當前mmproj已發起，未宣稱到達。

## 原生上游缺口與次序

1. `engine/src/nemochonk/pack/metal/nc_engine.mm` GGUF mapping 支援 IQ3_XXS/IQ3_S/Q8_0/F32/BF16，**type1 F16 未映射**；header遍歷對任一未識別type fail。優先支持真正72個小型HC F16，IEEE解碼成既有可安全使用的FP32；其他未驗的大型type1拒絕，不能混為BF16或全量展開。用原生CPU數值oracle、shape guard、ObjC++編譯回歸。
2. `test_nemochonk_tokenizer.py` 明列 tekken-num3 未核；不得改標成Tekken v15/Qwen。嵌入GGUF tokenizer逐token golden、中文/數字/控制token及完整文字一致性先驗。
3. GGUF load path 跳過 .strata 的通用 working-set guard；估算base/DMTP不完整。先把真實tensor bytes、repack峰值、DSA KV、CPU/Metal暫存、現役負載作可核驗資源計畫，缺資料 fail-closed。現有 Metal base DSA KV BF16，DMTP ring INT8不等於base INT8 KV；原生Metal單conversation，未具真四slot，不能冒充。
4. 上游 Metal build_mac.sh 使用 native clang++/Metal/MPS/Foundation；現有Mac SDK27.2可查，但 xcrun metal tool 缺失，暫以 host compile/CPU tests為可用階段，GPU LOAD/compute/金屬 shader編譯仍NOT_VERIFIED。不引入Python、PyTorch、外部推論服務或下載新模型。
5. 真實短context單路文字、原生量化 golden/品質；同輸入逐級32K/64K/128K/256K、base與DMTP/accepted率、輸出一致、速度/峰值獨立記錄。DMTP5 Metal目前要求相符原生spec-pack .strata greedy，generic MTP GGUF非等價。未找到匹配原始權重前不得啟用。 
6. Pixtral上游CUDA有oracle，Metal沒有現有mmproj/image路徑，不直接引入CUDA；移植原生視覺算子及真實影像embedding、圖文、多圖、工程圖與API工具，未驗能力UI不得先開。
7. 上游 Control import policy 目前拒絕非catalog community GGUF，僅為明確核實的Nano模型及metadata新增允許路徑，不整體關閉檢查。
8. 真實session/KV/GDP/cache/stop/rollback與1/2/4路，既有Qwen 256K不得回歸；不是把4個單路進程冒稱共享四槽。

## 核心共存 Gate（12:46最新）

正式目標：Mac Studio 128 GiB / 256 GiB 分別取得 Nano 單／雙／四路256K、Vision、DMTP與 H3 高清生成安全共存配方；256 GiB 無真機證據前始終NOT_VERIFIED。

- 只採最新已驗證的 H3 低記憶體原生配方，原 MAC-COEXIST-v1 Qwen4 成果永不覆蓋；不能用舊高記憶體 H3 或舊36.22GiB strict Free 當新方案唯一需求。舊數值仍可用作歷史對照，新的准入必須以真實增量和安全餘裕證明。
- 首先在現役保護及無其他高負載的窗口，量測文字編碼、人物參考、多人骨架、DiT、VAE、輸出各階段的 process footprint、Metal實配、整機Free/Wired/Anonymous/File-backed/Compressed/Swapout/壓力，以及階段耗時。估算與實測分欄；可回收候選不計成實際釋放。現有H3試驗已知低峰不等於完整階段整機實測。
- 以 Reclaim R2 實際回收回執、Director調度與安全資源計畫建立動態、分階段准入。合理 macOS 壓縮/Swap 可容許，監控持續換頁率/分配失敗/記憶體壓力/服務延遲；有顯著服務退化立即停止新試驗，不殺其他程序。沒有實測前不改正式生產安全閘。
- 先同條件分別量測 Nano單路與H3單獨，再逐步進入 Nano 1/2/4路、Vision/DMTP與 H3 22/124幀高清共存，真正每槽同時進展；比較 E2E秒數、token/s、P95延遲、帶寬競爭、GPU時間與畫質/骨架真值，不以HTTP200或進程存活宣稱共存PASS。
- 24小時及多輪真正推理與生成、128/256各真機、原Qwen4可回滾、全部舊功能不退化後才提出正式切換方案，由使用者確認。當前尚無Nano載入或共存實測。

每項為 PASS / FAIL / PARTIAL / BLOCKED / NOT_VERIFIED；只採真正通過的候選，所有失敗證據留存本地。
