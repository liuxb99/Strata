# R6-L1 真機因果驗收：已定位輸入差與下游放大區間，未修復精度

2026-12-24 Mac Studio M5 Max，總整合在獨立維護窗執行8/8合成工程圖實驗；原 Nano R1 8080 已恢復。獨立 reviewer 僅離線核對文件、SHA、trace 與 FP64 oracle，無重跑GPU或修改服務。本次來源 code 79407a964df8fc88881c526639a63b256650fd02、實際 host binary 9a5981468258c6f48209752efbd49ada046fd6c9fd7d405304c4e16162e6e9a5；原預編譯 metallib 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。

## 1. 嚴格因果控制（6+trace 2組）
同原始1800×1200合成工程圖、resize 1540×1036、8140 patches、2071 BF16 embeddings（span start281）、native RID1/slot0、2356 prompt positions 無 cache、同圖 SHA b75524479aa85a367c5cc24b6fabdf66f19274fb488811bde4a618fc6b4fc0e0、同prompt、engine、模型與mmproj，均HTTP200、rc0、同greedy原始回答SHA b3d50258dfef510e1da7ef5e1c3ddc331f37159b9501ac85055880761f6f85b0。原始 embeddings/token IDs 不進Git，只保存同源SHA及去敏統計。詳見 [causal-audit.json](evidence-20261224/causal-audit.json)。

| 組別 | 實際 encoder | 使用 BF16 | 第一 token logits | 狀態 |
|---|---|---|---|---|
| A0/A1 | CPU softmax | A | L-A | 兩新程序逐位元相同 |
| B0/B1 | GPU softmax | B | L-B | 兩新程序逐位元相同 |
| R0 | CPU softmax | 回放A | L-A | 逐位元控制成立 |
| R1 | GPU softmax（真實產出B） | 精確回放A | L-A | 因果介入成立 |
| T0 | CPU softmax + 診斷 fence | A | L-A | 本次trace未改最終logits |
| T1 | GPU softmax + 診斷 fence | B | L-B | 同上 |

A/B 全BF16 wire SHA 46b257574ae11e674cc5148cf5cfb96697222decefe82b326d631e7bac5c2ef6 / 0757c63e624faa8ee9e2b9a9c35097000df766cc8103d21f2c6df03fa3802e76；L-A/L-B logits SHA 4bd2b2728cb7f6c2441e9e8e1b6dff084681bc577e09df45b768cc5ba7207a11 / 395dd319acce78d394653a57bdc1566144ea1694073ebb2823bda39ffe93f96c。兩模式與前一輪 engineering RID7 slot2 原始 logits SHA 分別完全一致，故本樣本跨程序/slot/擷取錯位解釋不成立。R1 真實因果介入：仍以GPU mode1真實編碼B，唯有通過驗證的BF16 span換成A，完整262144 FP32 first logits回到A。

工程真BF16 A/B 6,362,112 values，81,809不同，2035/2071 rows改變；cos .999999967525、relL2 .000254853079（0.025485%）、max abs .00390625，最差row1221 relL2 .002627。First logits 262144/262144 float bits不同、cos .965993037692、relL2 .273888352905、max abs4.919348955（token1044），top1相同2051。不能稱無損或將相同對話推論為真分布一致。

## 2. 首個可觀察 Vision 差
Source兩版唯一開關為注意力tile CPU/GPU softmax，且GPU將QK、softmax、PV同一CB執行。Trace section1 patch 與layer0 section2/3/4 Q/K/V（RoPE後Q/K）首、中、末採樣列全相同；layer0 section5 attention輸出首次有差：row0 915/2048 values數值不同、relL2 6.97835452e−8、max abs1.192092896e−7。後續section6/7和各層漸增；layer29 middle row section5 relL2 5.972718213e−5，pre-BF16 projector三個採樣列 section8 relL2 1.730e−6～3.078e−6。**精確是哪個QK / softmax歸一化 / PV不同的浮點運算步驟仍NOT_VERIFIED**：未逐步擷取中間score、sum和probability，不能由本trace單方面判為GPU softmax bug。

獨立FP64 QK-softmax-PV oracle對同layer0 head0 query0完整inputs（Q128，K/V各1,041,920 F32）逐位元相同；兩個實際 attention outputs 54/128 bits相同。共同FP64 oracle：

| 版 | max abs | relative L2 | cos |
|---|---:|---:|---:|
| A CPU softmax | 5.164736e−8 | 1.607524436e−7 | 1（輸出精度） |
| B GPU softmax | 5.164736e−8 | 1.793775944e−7 | 1（輸出精度） |

兩者此單head均接近oracle，不能宣稱CPU對全圖／全層普遍較精確；FP64 row只是選一點，不降低任何品質門檻。

## 3. LM downstream amplification and observed routing
三個影像後序列位置（2328為第一影像chunk最後列，2351為最後影像列，2355為最終文字列）。Text prefix pos280所有採樣 LM cut均完全相同，支持差從圖像span傳入。Wide-residual stream 9216維 relL2：

| LM layer index | pos2328 | pos2351 | pos2355 |
|---:|---:|---:|---:|
| 0 | .000110285 | .000050997 | .000002214 |
| 9 | .000690052 | .000424824 | .000325054 |
| 19 | .121938072 | .018087477 | .014828541 |
| 29 | .249006387 | .074649629 | .248590737 |
| 39 | .203948659 | .183710977 | .239352443 |

MoE expert set在layer9所有採樣位置相同；首次可見較大路由差layer19 pos2328：expert set overlap9/10、順序4/10；有序10-slot weights relative L2 .1531284965（不同expert排序下此非按expert ID對齊的權重差，不能作同一expert量值）。layer29 pos2328 set8/10、order4/10；pos2351 set10/10但order7/10；最終文字pos2355 set9/10、order5/10。因路由與stream差異同時出現在9→19採樣區間，**observed routing change / large amplification 共現**；精確最早layer、各expert gate boundary margin、固定相同route的反事實未驗證。可能有其他recurrent/DSA/quantization間接傳遞，不可憑單一trace判定router本身錯誤。下一步：同源固定QKV逐tile跨mode比intermediate scores/probabilities/PV，再在相同BF16輸入擾動控制下縮密LM 10–19切點與gate margin，獨立驗證route邊界之前／之後。正式引擎不改、GPU softmax default off。

## 4. 可重現查核與限制
- evidence-20261224/trace-comparison.txt：既有 analyze-final 真機trace離線stdout；獨立重新執行analyzer stdout cmp完全一致exit0。trace/no-trace原logits SHA一致僅針對這一fixture。
- evidence-20261224/audit.mjs：只讀原維護窗原始資料、檢查8組檔案SHA、capture header、完整expanded token SHA、image source、payload SHA、原生position與同slot、receipts、重放結果，輸出去敏摘要。使用 node audit.mjs <保留的維護窗目錄> <原固定fixture目錄>；原始大tensor/logits與資料內容不提交Git。離線稽核rc0。
- evidence-20261224/SHA256SUMS：去敏證據SHA；同一approved synthetic fixture，非一般實務/照片OCR。沒有因果結果可將正式GPU候選升級為數值無退化；完整logits序列、非greedy、長圖、跨其他輸入/模型、loading與壓力競爭仍未驗。保持原R1 8080，未執行未授權服務或weights修改。
