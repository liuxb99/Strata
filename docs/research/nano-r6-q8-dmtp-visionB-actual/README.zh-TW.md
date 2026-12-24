# Nano R6 CPU Q8 Vision B＋DMTP Q8 head cohort 合併實機研究驗收
裁決：**已驗證範圍 PASS**：相同 Q8 七圖原始回答與首 token logits 位元一致；四路 native text 真 GPU decode envelope 跨越 slot 外 Vision CPU；有界FIFO、取消與 recovery；有限 DMTP 多 RID head verify實際 coalesce。未經授權不部署、不合 main，未宣稱四路長時 256K 、全序列/KV/MTP ring 狀態、任意圖片或混合深度完全驗收。
## 版本和條件
本機精確 merge 84ee8fdb5f7c7a422acbbdbc7d65ffdc168d2ef9，tree 9df4157cb981b79c53b79219ba4e60346b60e468；文字 parent a390370dd707099a26776fb732fd4b088a1b4c1a，B parent fbecabdf20615007f9bee098d3df1b9025e153a1 對應已發布同tree source f0e0dcbd1e77630ee40256c9a9314cbf51d2ed66。合併 engine source SHA256 354f8ad5b00787cace8ea440d585a3a975873302c286c1ddc8b5bc32fbff93a8；衝突收據三處：獨立 feature flags、STOP 分流、main routing；另 VCONT claim 成功後 begin text coordinator ownership，失敗退 lease/rows/RID，無重播。舊保護、MMProj2GiB、85GiB cap 不降，皆需 explicit opt-in，預設不變。
Native combined binary SHA256 3c0285e9d11b713fec8e85ee83ca38f2e1236761cc392c5ba027f09708c642e9，A c72bf4d345c4447aac1de5a2ff2bb2411f9fc3311863b5d04497c291ca51d229，official metallib 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba，Mac M5 Max 128GiB，原4×262144 Q4_0 KV/DMTP5 draft-k1；Vision CPU Q8 4workers，B stage及Q8 head cohort opt-in。模型SHA256 2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c，Q8 companion SHA256 18199f6884e5f5856571d97efcdbb61d21d7cd12c6fa9e56a0fdb85f0f144571。既有 A/BF16與Q8精度差不因此消失。

## 七圖與數值 gate（完整合併源、同Q8 A基準）
| case | OCR A→combined | QA A→combined | combined encode s | first logits 位元差 |
|---|---|---|---:|---:|
|official-big1024|5/5→5/5|5/5→5/5|39.942|0|
|official-code4217|1/1→1/1|1/3→1/3|11.919|0|
|official-shapes|1/1→1/1|1/2→1/2|8.151|0|
|synthetic-en-numbers-size|9/9→9/9|5/5→5/5|63.950|0|
|synthetic-engineering|9/9→9/9|4/5→4/5|68.810|0|
|synthetic-table|27/27→27/27|2/4→2/4|57.770|0|
|synthetic-zh-mixed|6/8→6/8|4/4→4/4|63.673|0|
|total|58/60→58/60|22/28→22/28||0/1,835,008|

7/7 raw byte exact；七向量262144 F32 共1,835,008位置全bitwise identical，relative L2=0、cosine=1、top1、top64皆相同。固定原 fixture/image/prompt SHA、seed43、temperature0、max1024，0 text load。7/7 native B scope receipt獨立通過，CPU slot−1 到真 VCONT handoff、retained rows exact release、Vision zero GPU命令/時間。這不是100% OCR/QA；prior imperfect fields仍在，scan-like 第8圖無基線，不列PASS；BF16→Q8量化非無損。692樣本 pressure1/Swapout135268382不增，min free20,224,016,384B；維護結束 exit0，原R1恢復2026-12-24T14:01:52Z（22:01:52 Taipei）。完整 comparison original SHA04b12f9bcbebd221415560d74c9f56ae0864b0dc6ce98ae1c2b8cbd1108152f5。

## B stage及文字cohort共存（實際）
- overlap CPU encode13.094586s，image RID5 native slot−1，zero Vision GPU commands/timestamps/ms，3,219,456 bytes retained rows；CPU完成前無 image GPU CB，之後184.874ms handoff真slot3，HTTP200/48 tokens、release。四個 text RIDs全CPU窗口真 decode CB271–274，GPU union5.57–5.75s/slot，max gap48.7–71.1ms；實際完整 active envelopes，不是四kernel同時常時執行。
- 四text各64有界DMTP receipt，63各在CPU窗口＝252；位置/acceptance recurrence/7 hashes全部結構有效。Accepted36/34/33/30 of64（僅初始有限 rounds、皆depth1）；124 cohort membership events，342 rows，41實際跨RID saved verify groups exact對應，錯配0；mixed depth NOT_PROVEN。
- queue peak2：A10/B11 ready取消各等量釋放、C queued never native send、D12 舊ready retire後入場，active CPU cancel completion後 DONE。四個text RIDs6–9真GPU包絡到最後取消，662–665 CB overlap，無同儕process退出。Recovery image RID14 CPU11.911902s，zeroGPU，slot1，HTTP200/48及row release；text RID13 HTTP200/3，1輪 DMTP accept1；語意文字未儲存，READY content未驗。37+95安全採樣，pressure1、Swapout不增，min free23.87/23.58GiB。原完整 trace SHA與 selected sanitized events見 provenance。Overlap→queue 依 unique pos+logits SHA+HROWS fingerprint對應初始64 rounds 256/256逐字段相同（不含RID/slot），非獨立請求身份或完整KV parity。
- 合併 diag和standalone B runtime不能作 controlled效能對比（trace設定與排程不同）。7圖品質load0，非4text負載同時圖像semantic oracle。

## 獨立文字效能參考（非合併吞吐宣稱）
同獨立文字 binary 9be92c90cdeefd8ebcf643513e2be0a4bb38e9846366fc340a13ebf75ef60f10，4×256 token 一對實測 trace-hash off；raw4/4、tokens/finish一致，wall8.3253685→7.922685333s，122.99756→129.24911 tok/s（+5.08%）。Cohort subset head dispatch335 vs原613（−45.35%，不是整體速度）。Correctness trace-on 4×65 tokens，163/163 rounds及7 hashes相同，96/163 accepted，52 actual saved groups/0 mapping errors；此高診斷成本反而93.99→83.36 tok/s。合併版未做同條件 throughput A/B，不能將5.08%直接算為combined改善。深度皆1、未驗mixed depth、未測near-full256K、完整 native emitted id/KV/MTP ring未驗。

## 去敏證據與可追溯
- quality-raw-receipts.archive.json 含7個原始 synthetic/official raw答案（僅一份每組，A及combined receipt SHA皆核一致）。quality-native-timing.archive.json 包含原生逐圖 timing去識別及memory樣本；quality-review.archive.json 含獨立真值分欄/全向量摘要／native receipt與原 comparison-summary.json；每個archive entry有內容SHA256及UTF8文本，可本地解封重驗；無原圖/權重/原始logits。
- combined-overlap/queue 標準事件選擇 trace：synthetic control only，保留 native RID/seq/GPU時間、DMTP/cohort member與Q8 receipt hashes；opaque request/PID一致代換，無 prompt/私有路徑。獨立 reviewer JSON及原完整trace SHA見 provenance；原未去敏文件留隔離環境。standalone-dmtp-text-ab.archive.json 明確分開獨立文字真實 A/B。
- 此次僅推研究分支。正式部署、長時穩定／near-cap256K、多圖/4text壓力內容品質、混合depth、完整 token/KV/MTP state、故障恢復其餘缺口均以 NOT_VERIFIED 保留。不得將 A/B 本次有限 PASS 外推。
