# Pixtral GPU softmax FP64 小型合成驗收（獨立複核）

2026-12-24 19:48 +0800 總整合實際執行既有 `fc77ba76be6c4e882b15d999d08712e53cdeb856` fixture，報 exit=0。原始 stdout 末行 PASS；此目錄無單獨exit檔，不捏造。執行 binary SHA `96f7df81053e4bd16453bbb71b73142ea6cf1f6950a684aa8d3933463e5f834a` 由總整合執行前核驗，原MSL SHA `9bc5e3bc6a7e407f3ed1665ef8a19dad82428be8bce132985a2a79d0f039546c`。唯一 GPU 實測來自該次；子代理唯讀取得，未重跑GPU、未改服務。原始 101,841B stdout SHA256 `64a3bcb07bd8ac2ab03c9bd26f60816aef15225f072f5a4426759e0d71dd61af`，前後 98B 資源 JSON SHA 均 `1f95a162baaf32fbae04c0c5a91be4997ffc038cc3cbfaaa35eef42450244b49`，逐位元複製比對後歸檔 `evidence/vision-fp64-metal-20261224`。before/after 都 running=1、queue=0、pressure=1、Free=33,208,221,696B、swapout=135268382；故觀測端點不變，而非證明完整執行期間峰值或 Strata 吞吐未變。無第二模型。

## 直接 Softmax：CPU 原版與 GPU 各自對 FP64 真值

| N | CPU RMSE | GPU RMSE | GPU/CPU RMSE | 9 rows 誰較接近FP64（CPU/GPU/同） |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | N/A | 0/0/9 |
| 31 | 1.91642e-9 | 2.71575e-9 | 1.417 | 4/1/4 |
| 128 | 9.26502e-10 | 1.36425e-9 | 1.473 | 5/0/4 |
| 256 | 3.50068e-10 | 3.84956e-10 | 1.100 | 4/1/4 |
| 257 | 4.81634e-10 | 5.16141e-10 | 1.072 | 4/1/4 |
| 1024 | 5.13684e-11 | 8.79040e-11 | 1.711 | 5/0/4 |
| 2000 | 6.11168e-11 | 6.59903e-11 | 1.080 | 5/0/4 |
| 5476 | 1.37968e-11 | 1.93385e-11 | 1.402 | 5/0/4 |
| 12100 | 7.54511e-12 | 8.03332e-12 | 1.065 | 5/0/4 |

8個非平凡shape aggregate RMSE均CPU較小；全部81 rows 共37 CPU、3 GPU、41 tie（包括 N=1 九row）。GPU max abs 3.29989e-8（N128），CPU 2.66058e-8；固定 fixture 閘（max abs≤2e-6、RMSE≤2e-6、cos≥0.999999、row sum≤2e-6、0 NaN/Inf、0 負機率）均通過，3種非有限輸入及 guard 反例均由 exit0 證明門檻通過。CPU 较接近不等於 GPU 已造成實際模型畫質退化。

### 巨大 ULP 不是巨大絕對誤差：可重現 subnormal 假說

所有 GPU ULP>256 的 direct 軸僅出現在 row5（exp(-80..-124) 尾質量）和 row8（較大動態）。從已知 exact FP64 truth **純CPU**重建：round-to-FP32 後若是 subnormal，假設 flush=0，計算相同 ULP 與 hist。16/16 非平凡 shape×這兩row的 max ULP 與實測**完全相同**，16/16 `>256` histogram bin count 相同，最大 7,929,304（N128 row8）；row5 max abs 每形狀均精確匹配 `6.0546018954011858e-39`，RMSE 極近；其他 bucket/row8 normal RMSE仍有差別。N12100 row5 正確 truth-round subnormal 4304個，row8 1987個；GPU `>256` 分別2690/1264，與純flush預測一致。故資料強烈支持 Metal 次正常值被flush至零是巨大 ULP 的主因，**不是獲得逐元素GPU raw dump的證明**，目前未區分exp/除法內部flush，也不能聲稱每個subnormal或GPU所有誤差皆由flush造成。正常概率餘項的常規 FP32 exp/reduction 誤差仍存在，不能抹除。`subnormal.cpp` / `subnormal.log` 可CPU重現；不為此修改閘門或正式kernel。

## 完整同一CB注意力：同Q/K/V、FP64 QK→softmax→PV 獨立真值

| N | A=CPU softmax 路徑 RMSE | B=GPU softmax 路徑 RMSE | 3 rows CPU/GPU較佳 |
|---:|---:|---:|---:|
| 31 | 9.40171e-9 | 9.33880e-9 | 2/1 |
| 257 | 3.68120e-9 | 4.28324e-9 | 3/0 |
| 1024 | 2.10760e-9 | 2.38548e-9 | 2/1 |
| 2000 | 1.49043e-9 | 1.62313e-9 | 3/0 |
| 5476 | 1.03377e-9 | 1.15901e-9 | 3/0 |
| 12100 | 7.87688e-10 | 9.26494e-10 | 3/0 |

6/6 shapes 的 A/B QK 逐值完全一致（同樣實際 MPS FP32、QK_B_VS_A全0）；因此可把其後差異追溯至 softmax 及後續 MPS 結果，不混淆 QK變量。完整輸出比較，GPU僅N31 aggregate RMSE略優，其他5 CPU較優；逐18 rows CPU16/GPU2。兩路對獨立FP64最差 abs `4.8738379387902597e-8`，最差 cosine `0.99999999999999012`（B N12100 row2），全部既定 PV/QK gate PASS。注意即使 QK 相同，PV採用的 P 不同；raw logits、同P的FP64 PV以及全FP64均有獨立log。沒有證據顯示GPU softmax改善所有精度，也沒有證據由這個數量級的合成差異直接推到模型/Nano OCR退化。

## 可重現與裁決

`awk -f summarize.awk fixture.log > row-summary.tsv` 精確輸出 direct 81行、full 18行，含逐row abs/rel/RMSE/ULP/cos 與較接近reference判定；原始完整 histogram 留 raw log，source/原始log/衍生物 `shasum -a 256 -c SHA256SUMS`。`clang++ -std=c++20 -fno-fast-math -O2 -Wall -Wextra -Werror -I<repo>/engine/src/nemochonk/pack/metal subnormal.cpp -o /tmp/subnormal` 純CPU重建，不需要模型或GPU。

**PASS（bounded synthetic）**：9 shape fixed-logit、6 full attention shape及故障反例，所有既定精度閘通過。**比較精度**：CPU softmax多數更接近FP64，數量級極小；保留原數據。**NOT_VERIFIED**：真實模型30層/16頭的所有數據、BF16 embeddings、greedy/取樣/圖像理解/OCR、與CUDA獨立oracle、長時間常駐/服務品質。依 `VISION-FP64-ORACLE.zh-TW.md` 的逐層bounded trace方案再證明；不以此宣稱正式模型無退化或強制FP32最後位相同。
