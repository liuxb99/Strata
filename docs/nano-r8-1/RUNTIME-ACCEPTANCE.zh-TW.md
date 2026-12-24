# R8-1 實機 Metal runtime 原始碼驗收（2026-12-24）

完整候選 shader SHA256 d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372，311727 bytes。此工作只在獨立合成資料，無第二模型，8080 未中斷。下列是按順序完成的實際真機，不是 source compile 或模擬：

| 試驗 | 結果 | 驗證範圍 |
|---|---|---|
| exact-fragment runtime library | rc0 | 40 Q8 case、10,000 group、40 router case，完整位元、guards、獨立 CPU oracle，含 non-dyadic、NaN/fixexp/tie |
| 全 MSL4 headers/type compile-only | rc0 | runtime metal_tensor/MetalPerformancePrimitives 型別能力；未 dispatch |
| 完整 exact-source runtime library | rc0 | 184 symbols，inventory SHA4942e3b77e1610299540bdaedec490ba21a2eba6579380ea670a489260d62e40；2.03328s，child maxRSS40,124,416 bytes，Metal alloc65536→65536；無 compute dispatch／model |
| 完整 runtime library typed fixture | rc0 | routed20、shared32、multi8、independent scalar1280；grouped/singleton、legacy T4、shared Q8/M1..8、multi per-row 全位元相同；guards PASS |

typed fixture 為完整原始碼 runtime compile 後的真 Metal dispatch；使用合成有效 IQ3XXS/S 量化資料、實際 ExpertEntry GPU pointer、兩個獨立權重 buffer 及 in-repo canonical IQ table。實際路由 W1/W2 K/rows 不縮減；shared 測試為輸出32列，K 完整3072/4096；scalar oracle 選定16 output rows/pair，stage2 dyadic exact，stage1 激活 CPU tolerance 僅佐證，不替代 batch 全位元 gate。不是全模型、不是跨槽 state/KV/DMTP、不是正式服務吞吐、不是 offline metallib 一致性。runtime compiler 與上游 offline compiler 的全模型對照仍 NOT_VERIFIED。

原始 stdout/status/resources 逐 byte 保存於 evidence/，無模型路徑、配置憑證、私有權重或原始請求。所有已觀測壓力為1，Swapout 135268382 未增加；最低 Free 以 raw free_pages×16384 bytes 核算。

## SHA-pinned bench-only runtime MSL loader

在本機獨立研究 host 增加 --r8-runtime-msl SOURCE，只認上述已實測精確 shader，regularfile/<=1MiB/UTF8/完整 bytes SHA；先讀準確資料，Engine 在開啟模型前由相同 bytes 編譯 runtime library，避免 TOCTOU。禁止和 --metallib 或 offline SHA pin 混用。必須設定 NC_R8_XSV_MSL_SHA256 精確 SHA、NC_R8_XSV_NT8=0|1 明確對照；其餘原始 X0 gate（target-only、Q4、4K capacity、TMAX256、RO、repack0、no-spec、不 serve、不 slot）不變。沒有在正式入口設定 NC_R8，沒有生產切換。

僅在單一模型已授權維護窗執行，實測前必須確認原 8080 完整釋放、warm file residency、Free/pressure/swap 門檻及 exact rollback。先同一 binary 對照 OFF official pinned metallib 與 OFF full runtime source，逐 T 的 X0_FINGERPRINT 16 筆真正 active FP32 logits/uint32 argmax SHA、X0_ROW_FINGERPRINT 72 筆逐列及 X0_SEQ_FINGERPRINT 8 筆基準；據此證明或否定 compiler 動線等效。其次同 runtime source OFF/ON 對照 S8-0；profile 另行跑，actual position 8..15（不是 4K/256K）。任何缺樣本/非有限/argmax 差異/重複不相同，停測而非 PASS。相同槽的 T 不同代表同一序列的不同 forward 視窗，不能代替跨槽 batch-invariance 與狀態測試。

    NC_MAP_RO=1 NC_REPACK=0 NC_TMAX=256 NC_R8_XSV_NT8=0 ENGINE --model EXISTING --metallib OFFICIAL_LIB --bench x0-forward-r8 --ctx 4096 --kv q4_0 --no-spec
    NC_MAP_RO=1 NC_REPACK=0 NC_TMAX=256 NC_R8_XSV_NT8=0 NC_R8_XSV_MSL_SHA256=d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372 ENGINE --model EXISTING --r8-runtime-msl EXACT_SOURCE --bench x0-forward-r8 --ctx 4096 --kv q4_0 --no-spec
    # only after baseline passes: same runtime source, NC_R8_XSV_NT8=1

上述整模型 benchmark 尚未執行。任何速度估算不得當成實測結果。

## SHA256
622d887acd16264aac94eb8a915a11340b0ddca86c8dd4007fcb1635e08ecace  r8-full-library-probe.mm
a042a9b1bc366a5f03fb794c8211a8f7184a7590dabc7d8e06ff8177a34cffdd  r8-full-library-probe
b1699093d90aa7a20070b8c996fd8fd5941cfbaca644fbbdf1ddc4f655422ea4  r8-full-typed-fixture.mm
814b1d6208ec861dd3bb73f76b5e733e56201fa75222fd22c750e1bd963f586f  r8-full-typed-fixture
02c7c10e1f9bd3e10fdae0893843451d0dd3f165da310eeb6b3b5313180c9d00  full-library.resources.txt
727d4f58064c6ed92c3883a08d22e5c53b8a6dff130c2b458174dcaad2118002  full-library.status.txt
513c3de7806d3523fa4a783dcfbd9a4a37f83f5538c9a2d9bad7aa6ccb04395e  full-library.stdout.txt
9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa  msl4-capability.exit.txt
62890e3fca57a8a4fe3e80fec60f12519ad04399230215dd184a16294d112e1c  msl4-capability.stdout.txt
e6a7fd2a712f5c68591e9f0747792b5e7eb962aad6dc6560bfadfddbc8bb2597  subset.resources.txt
727d4f58064c6ed92c3883a08d22e5c53b8a6dff130c2b458174dcaad2118002  subset.status.txt
68185684ee37f74de387a3373f5eb5b70a0444cb1590189da7b4d3c63789c242  subset.stdout.txt
7301d94e8b4e707e195c05199bbc8ebc1b51e66dc5d3c0b4b1310ba839be9020  typed.resources.txt
727d4f58064c6ed92c3883a08d22e5c53b8a6dff130c2b458174dcaad2118002  typed.status.txt
1b53984ef601ad83d9d0cd6351c24277d9ec9cfd43e51966f944f967c3938720  typed.stdout.txt

最終 loader host compile rc0 ARM64 binary 409d69494cbfdde48b4f56d44151f4baaa3d03847b86cc049985e5d39d04d712；engine source 2c21d6434cf0cc3d12265b322e1a73449e4a69066ad2174562240e8c66315894；build log b81d47cb72accbc45cf3124225bf203e0469d096b0fa64c3043c25ae3945f327。實際 CLI version PASS；serve opt-in / missing pin / bad source / mixed --metallib 均 rc2，未載入模型。ON T1 刻意走真正固定 NT8 路徑，保留與 OFF/seq T1 位元差異作為診斷，未使用 singleton fallback 掩蓋；未來服務單槽 fallback 另行設計。

整模型原始 BF16/F32 計算精度不放寬：OFF original official vs runtime OFF 需要真逐 row hash 驗證；ON T1 與 OFF T1 hash 及 sequential reference 必須一致；同槽 T2–8 每列 max_abs 各自對照原始 T1–4 最大 5.24520874e-6 的實測 envelope，超過則記錄數值退化，不以 argmax 相同代替。真正跨槽 mixed-state S8-2 尚未測。
