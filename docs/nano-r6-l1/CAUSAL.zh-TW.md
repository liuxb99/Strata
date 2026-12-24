# R6 L1 Vision logits 因果隔離（不改正式取樣／推理配方）

基準 5e3827b7b56f4fc22cd4bdd93348951498fb7850。先前 mode0/1 的 7/7 同圖與同提示詞 greedy 原回答逐位元一致；engineering 1800×1200→1540×1036/2071 embeddings、PP2356、native RID7 slot2、cached=0。第一 token logits cosine .9659930377、relative L2 .273888353、max abs4.91935、top1相同、top64 overlap53/64。原始 BF16 encoder A/B relL2 ~1e-4（其他圖）。不能推定該 engineering logits 差均是 GPU softmax 或 MoE/量化敏感性，更不可宣稱無損。原碼 image prefill 一律不重用、reset、原實際 BF16 逐列轉FP32、plain LM，最後文字chunk寫 LOGITS/OUTTOK fence。Capture 位置經核相同。仍缺同mode跨程序負對照與固定 embedding replay。

## 私有受控 fixture only
僅在隔離研究服務/單一可信合成圖與同 prompt 中，由操作員啟動以下 env。禁止在現役／業務請求啟用。
- NC_VISION_CAUSAL_RID=1 (1–32；指定真native RID)，NC_VISION_CAUSAL_IMAGE_SHA=實際圖片完整SHA256（源PNG，必須與 server temp bytes相同）
- NC_VISION_CAUSAL_DIR=本次專用新建空目錄 0700，NC_VISION_LOGITS_DIR=另一0700空目錄，NC_VISION_LOGITS_MAX_RID=1。原生 capture 只寫一次固定檔名 input.bin、used.bin（O_EXCL/O_NOFOLLOW,0600），無法覆寫。未設上述 env 不做原始資料讀取或額外 fence。
- Optional NC_VISION_CAUSAL_REPLAY_DIR=既有另一 capture dir（同uid 0700且 input.bin 0600）：仍完全執行實際影像前處理、Vision原生GPU、原安全admission/fence，替換**唯一** request-owned BF16 span 前要求 source SHA、寬高、span start/count、完整 expanded LM token IDs、native slot 一致、payload SHA 完整、有限值；額外 replay rows+token scratch 按保留預算暫時收費。本次 input.bin 仍是當次真實 encoder輸出，used.bin 是實際送入 LM 的那份。沒有任意路徑請求參數。二者頭部 magic NCVCAUS1/version1 + 實際shape/start/count/tokens/slot、source SHA、payload SHA，後續 int32 tokens 與 uint16 BF16。限32MiB來源、8192tokens、3200rows/3072width、單圖greedy 1–1024 output。完整內容屬於 fixture 衍生數據，勿外傳。保存 receipt: binary/metallib/model/mmproj/draft/prompt/image input SHAs、native PID/RID/slot/position、actual input.bin/used.bin/logit file SHA、rc、完整合法回覆。
- Optional NC_VISION_CAUSAL_TRACE=1 另跑，勿混入速度比較或無trace的因果控制。trace.bin NCVTRC01+標籤 records+END；Vision CPU 已有 fence 後抽固定首/中/末row：section1 patch、2/3/4 Q/K/V、5 attention value、6 attention projection、7 residual (layers0/9/19/29)、8 final projection；section10/11/12/13為layer0、head0、query0及全K/V、真輸出，離線FP64直接對這次真QKV計算，不將CPU或GPU預定為較準。LM prefill diagnostic-only fence 抽layers0/9/19/29/39，section20最後row三寬流9216維、21實際選中10 expert IDs、22 weights（是routed層才記錄），pos是同chunk實際最後token位置。原fast/normal不改kernel，診斷時額外分割CB，故必須單獨證明有／無trace的原始輸出一致才可解讀因果。受限512 records/16MiB，任何失敗不輸出完整trace END，不能假PASS。抽樣切點不是全序列、未覆蓋route logits排序邊界、非同route的因果證明。
- CPU analyzer: nc_vision_causal_analyze.cpp 接兩份trace.bin，驗文件完整、尺寸、有限值、無重複鍵、同切點、route order/set overlap、per-cut relative L2/cos/max abs；同時對兩份各自真QKV算FP64 oracle，報差而非設定容差。可用 logit-ab 另驗完整第一token logits。Trace 無模型效能意義。

## 最小實驗（每次固定同圖、prompt、seed、engine、slot、位置、max_tokens，原保護不變）
A0：同 mode0 新程序各1次 (RID1 slot0)，不開 TRACE，兩份 capture；先測同mode跨程序差，另建同實際slot重複。若與既有RID7不同slot不可直接當既有差變因。
A1：同mode1跨程序重複。先看 input/used BF16 payload SHA，確認是否同一 embedding 仍有最終 logits 不一致。
R0/R1：分別mode0/mode1精確回放 A0 capture的 input.bin，必須兩份 used payload SHA==A0；仍執行真encoder、對照輸入只變回放後 BF16。若固定 BF16 仍偏移，排查獨立slot/process、GPU reduction/allocator、state/indexer或觀測誤差；若固定 BF16 逐位元一致而原mode不同，才縮小到輸入差造成下游放大。
T0/T1：同原素材再用 TRACE=1 跑真原始mode0/1，及固定相同A0 replay。與無trace logits先比，分離trace擾動。定位最早切點量變、route set/順序第一次差，對照FP64 row oracle；不要將route差誤當第一根因。
若需要更強因果，只在隔離工具新增更密切點／完整route margin，勿從未捕捉數據硬猜。品質等字串不等分布；只量first next-token，長序列與取樣需另驗。原實際GPU與模型未執行、本次候選未推。

## CPU 實測
原生 CommonCrypto SHA256 wire roundtrip、wrong slots/tokens/geometry/source SHA、非finite、變更payload hash、no overwrite PASS；FP64 合成 QK=0, V=1/3 期望2，正對照 max_abs0, 相對L2=0；故意錯輸出3 得 max_abs1、relL2=.5，證明 cosine=1 亦不能掩蓋幅值錯誤。Host ObjC++ source engine+Vision syntax PASS。所有是CPU／host，不是實際Nano結果。禁止載模型或執行GPU直到總整合受控維護窗。
