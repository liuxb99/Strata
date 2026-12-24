# Nano Metal packed Q4_0 DSA KV 實機部署驗收
2026-12-24 Mac Studio Apple M5 Max 128GiB。使用者要求先啟用官方 Q4_0 KV，基於官方同架構 Nano CUDA c09449a6aa6e2f2f41a28ef77e7ce58dc6f16725 之格式，Metal 為增量移植而非宣稱上游 Metal 已提供。原官方 metallib 原封不動，Q4 supplemental kernel 透過原生 Metal runtime 編譯。不重新下載、重重量化或修改主 IQ3 權重。Vision BF16、DMTP5、Monitor/Reclaim 與原 4×256K 維持。

- 原生 source a67d38fc94800124ad4a15ebafe46c83408dc5a7。binary SHA256 2b896112c96cf069aee15335eb01cd86af4c31b9c952e3c99ddd629671166673。官方 metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。
- 前一已成功 FP16 四槽部署 source a113f4a7 / binary 95259d6d…，同 NC_TMAX2048、NC_REPACK0、ctx262144、4槽、cap85GiB、DMTP k1、Vision staging2048MiB。唯一新增 --kv q4_0。
- Native 日誌實際確認 DSA KV format=q4_0 row_bytes=144 indexer=fp16 indexer_row_bytes=256 context=262144，API /metrics 回報 kv=q4_0/indexer=fp16。無FP16全KV持久副本。MTP ring維持INT8、indexer未量化。
- Post READY device allocation FP16 69,606,670,336 → Q4 63,432,654,848 bytes，**實際恰減6,174,015,488 bytes =5.750 GiB**（64.826→59.076 GiB）。這是Metal device allocation，不是整機可用RAM/Free之因果保證。Native cap85GiB與10GiB reserve不變。

## 數值/反例
- CPU synthetic官方Q4格式，與原F16/BF16 attention cosine>0.985（原官方門檻），不稱位元無損。
- 同模型無關的Metal小fixture真GPU：2050行、590400 packed bytes mismatch0，pos6/2048/2049 general和split attention最大差5.96e-8 vs **同量化參考**。
- 獨立擴增fixture：3001行 random/正負tie/zero、864288 bytes mismatch0；dense2047/sparse2048/2049/3000、nsplit16/32 最大絕對差1.863e-7。第一次獨立測試oracle誤以16 split讀32 rows，exit6留存；修正測試迴圈（沒有更動GPU kernel或容差）後PASS。
- 獨立review無明確阻擋真模型gate；B2未用於正式serve的future host row ABI仍固定FP16 offsets，不宣稱Q4 device row-batch。K/V量化有誤差，不能宣稱與FP16輸出無損。

## Mac 8080實機短流與長文
| 檢查 | 結果 |
|---|---|
| 4×262144 slots、每槽獨立 | PASS 配置；Q4自身sequential vs parallel 4/4逐字與token counts一致；含greedy一token及non-greedy seeded |
| 原生GPU timestamps | PASS 4 distinct RIDs，187 intervals，264跨RID重疊，最大同時4 |
| DMTP5 | PASS 短流，70/148=47.3% accepted，四請求均HTTP200；FP16先前88/161=54.7%，不同生成/投機結果不可假稱更快 |
| Vision BF16 | PASS 448正確房屋／屋頂／門／太陽顏色，4.657s image encoder；image後文字391正確 |
| 原Monitor/Reclaim | PASS 現役UI與128GiB帳本、未確認回收POST400，未宣稱此次回收數量 |
| Long recall | PASS 32,596 prompt tokens + 6 completion，正確 NANO-74291，HTTP 20.252s；同先前實驗的文字素材但HTTP template少10 token |
| System | 各guard正常，實測46採樣最低Free0.300GiB，Swapout135268382不變；驗後Free0.449、File-backed48.410、anonymous68.969、compressed5.533GiB，受OS cache/compression變化，非直接Free增加 |
| 狀態 | FULL_Q4KV_FOUR_SLOT_HTTP_VISION_NEEDLE_PASS、COMPLETE_RUNTIME_RETAINED；真正式服務保留，舊FP16四槽原plist及binary保留 |

四槽各自近滿256K長流、更多語義品質/多圖、完整數值Q4 vs FP16長文，長時吞吐及H3共存均 NOT_VERIFIED，後續另驗；未降低標準或強制增加cap。

## 原始回執雜湊
- 36607b19829bd7deaefd6dd3868a9ab27c2785f39a7b51c92d64490d7ff0d077  activation.log
- f1fa286c0e62e55076e5272cd9ecb5d944f296a9dfa4f78dd97a2568c763cbb0  http-text-test.log
- d61e01b8d7b8fc6ae01bb38573b9b3f1b35f3d767c7c772bee2a209204b94c9f  http-vision-test.log
- 20120b92ce9befec8662104d393ab91111ab21c96866a56ae77fe2a7f1c7f64c  http-dmtp-test.log
- c2a7d8959779edf7eb85171b4107581182a08da6fdc939b5dddda7d9c8221918  http-native-overlap.json
- da8bec912d6a40400a7dc938e7e39419455983043ae03b9542418de469ab92dc  http-needle-test.log
- 77c8e9e49f2ab6e8e373a0dc6a3b1c997d7f9619ca781282492d199bac5935a5  candidate-slots.json
- baeeb98d42b1358d0c143e8e3befbcd4b1682c8d8c7bc24f073be58c84a0a835  candidate-models.json
- 7b60af9f336cf4bb7788c8d18e53201e579795fc1add086be092fc3770da8942  activation-memory.log
- 6aa5e48d5ee7fd3204d752906f3ed61fc49a169d0c23d49a33c9ec19ecfbbbea  engine-acceptance-snapshot.log
- a9a3b184458bad778235402fa91cc0d1ce969e5545401be63a4e5a3ad506a9d8  persistent-launch-config.sha256
- 24753315f8473914640601e840fe67f6ca86afc74c5758a0ed0d4152d08b4de6  operator GPU fixture (2050 rows)
- 57d9742483596c765d84396ed9af4e4d66cd1c16ecb20a910d157d0bff62996e  independent extended GPU fixture corrected oracle

實際Q4登入啟動配置已安裝/enabled。只停用之前已停止的FP16四槽自動登入，原plist完整保留；未重啟現役；尚未重開機驗證。
