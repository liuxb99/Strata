# Nano MXFP4 S1/S2 原生記憶體候選

起點 232fbce47；依 Claude 90b69083a49e293d68db7e2222f41b2ab0c9b571 研究，S1精確專家 chunk、S2只失效完整且不與任何專家頁重疊的已不用來源頁。全部 default-off，保持原模型、原 Metal source pin、Q4 KV、DMTP5、CPU Q8 Vision、四槽256K、85 GiB cap。

- `NC_MXFP4_EXACT_CHUNKS=1`: 僅配對唯讀 MXFP4，禁止跨完整非專家頁；邊界頁、原始秩及專家 GPU 位址正確性不變。
- `NC_MXFP4_TRUNK_SRC_RELEASE=1`: 必須 S1 已開，所有分片先核對區間、頁面及 modified=0；保留 header、尾端不完整頁、所有 expert buffer；msync MS_INVALIDATE 無寫入、不碰其他文件，候選測試期間僅此一份模型載入。任何故障返回 load error。
- `NC_MXFP4_RESIDENCY_AUDIT=1`: 只對候選完整頁量測 mincore，記錄實際前後頁及 dirty，不以 Metal 配置量冒稱實體釋放。原 Monitor 的 physical-owner 欄位仍未做完整實體歸因。

CPU：20,000 個隨機區間 complement 與獨立 page oracle，2 個真實 header-only 分片（56 expert descriptors）；明確輸入在 header-geometry.txt。測試 `clang++ -std=c++20 -O2 -Wall -Wextra -Werror engine/src/nemochonk/pack/metal/test_nc_mxfp4_ranges.cpp -o ranges && ./ranges < docs/research/nano-mxfp4-memory-s1s2/header-geometry.txt`。不讀模型 payload。獨立 reviewer 核對原始碼、56 個區間、7 個 CLI 拒絕案例 ACCEPT。

主機編譯：既有 metallib SHA 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba，candidate binary 658667589cd5c0782bb63ac0449c684006cb38247886bb25ff44be5ab8657da8；runtime source SHA 9acd86651c5196df91a1c772b492e2fdf5a43e815cb72704dfc063043c490196 未改。編譯、隔離驗收與正式部署分開。

## 原生實測（2026-12-25）

E0：限定範圍，現有 fbr_census，913檔，52.374 GiB resident（皆 mapped），未歸因13.446 GiB，187 open errors、242 pids denied；非完整系統歸屬。舊 IQ3 不存在，複製來源快取=0。MTL Compiler footprint 約0.159 GiB。保持保護名單及回收政策，未強制清理。

4K 金樣 A0（預設）/B1（S1）/C2（S1+S2）/A1（預設）四臂，72 位置回傳的 logsumexp、top64、指定64個 logits 二進位完全一致。固定8 SHA a13fbabb16d3e0944e9bd7a53ea3d1bfa4bee4ff7dd073de03165540738eb2bf，固定64 SHA 29cf81e33ed57b2f5b75f1985586e3f86e7d4598b9c7f2f9e09fcf07db003603。這是抽樣金樣，非全部 logits/全上下文驗收。S1 4→56 chunks、Metal span 從 50,776,883,200 B→47,916,646,400 B（−2,860,236,800 B=2.6638 GiB）；S2 source full pages 5,446,615,040 B resident→0，dirty 0。復原原8080。實體加總不可將 S1 與 S2 數字重複相加。

## 完整四槽配置短負載 A/B/C（ABCCBA）

相同 candidate binary、兩分片、ctx262144×4、Q4_0、NC_TMAX2048、Q8 Vision、DMTP k1、85 GiB cap。一次僅一個模型進程；A=all off, B=S1, C=S1+S2。全部六臂四路短問題及一張既有測試圖的完整 API message SHA 一致，文字4/4正確且實際同時4槽、Vision 4217 正確、每臂 DMTP 同為81/130。原生 READY capacity 與 strict free（GiB）：

| 臂 | READY Metal | READY free | 短負載後 free | 四路短負載秒 | Vision 秒 |
|---|---:|---:|---:|---:|---:|
| A0 | 70.9143 | 13.1727 | 12.1778 | 2.279 | 13.498 |
| B1 | 68.2505 | 13.1981 | 12.3430 | 2.172 | 13.360 |
| C1 | 68.2505 | 18.3772 | 17.3880 | 2.189 | 13.384 |
| C2 | 68.2505 | 18.3651 | 17.3670 | 2.165 | 13.613 |
| B2 | 68.2505 | 12.9659 | 11.8237 | 2.188 | 13.410 |
| A1 | 70.9143 | 12.6703 | 11.8218 | 2.146 | 13.547 |

334 個 OS 採樣皆 pressure1、Swapout 135268382 無增量。C2 READY 後只讀分片 mincore 37.470078＋7.172028 GiB =44.642106 GiB（原本49.71466 GiB，來源駐留減約5.073）。各 C 實測 invalidation 前後兩片合計5,446,615,040→0 bytes，modified0。中位 READY Free A12.9215、B13.0820、C18.3712 GiB；C-A +5.4497 GiB，C-B +5.2892 GiB。短負載後 C17.3775、A11.9998 GiB，差約5.38 GiB。瞬間整機統計不能保證長跑節省；S1 單獨的配置下降與 Free 不可相加。所有原始量測保存在實機，去敏結果附 service-matrix.json SHA f7fd5149728f8cdf6a84ac3a504c04a66bb36446f5250ebca2878b646a2bfc5d。

正式8080原版 bootstrap 已恢復；測試 wrapper 在 transitional null engine 時輪詢 TypeError，非服務故障。另行 GET slots 與 metrics 確認正常四槽256K、壓力1、swapout不變、Free13.355 GiB。維護結束，未部署新候選。

限制：長上下文各槽實際填滿、單路長輸出與完整 TTFT／P95、GPU長跑、完整真圖OCR、取消、H3共存仍未驗；不可宣稱全部正式驗收。P4／動態工作區另外隔離研究，不混入此單變數證據。

獨立 reviewer：限本次已驗證範圍 ACCEPT。抽樣金樣 72 位置的 top64/指定64/LSE 比對；30/30 完整 API message SHA 一致，含 reasoning，usage/stop 與逐請求 DMTP 接受24/52、32/36、15/28、10/14一致。334 service + 26 golden =360個 OS sample pressure1、Swapout零增量。正式受控 rollout 仍需使用者當前授權；保留原配置及回滾。
