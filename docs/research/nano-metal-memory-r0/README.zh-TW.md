# Strata Nano Metal Memory Optimization R0（研究）

日期 2026-12-24。基準：正式版 `a113f4a70625ccef9f81fd5c21f26d1325167ded`，Mac Studio M5 Max 128GB，Nano IQ3_XXS 單份權重、4×256K、DMTP5、Vision，Metal device 64.83 GiB。

**裁決：R0 原始碼調研與帳本完成（靜態分析）；Mac 實機一律 NOT_VERIFIED。** 未在 Mac 執行、未重啟 8080、未下載或量化權重、未動 main。

## 結論

1. **帳本可信**：由原始碼推導的配置模型對上 6 個既有實測錨點，誤差 ≤0.28 MiB（`python3 nano_mem_ledger.py --check`）。64.83 GiB = 共享權重等約 41.4 GiB + 每槽 5.864 GiB × 4。
2. **最大的無損浪費是每槽一份 prefill 暫存**：每槽 5.86 GiB 中只有約 2.66 GiB 是 decode 真正需要的（KV 2.5 GiB + 小狀態）。另外約 3.0 GiB（HQ/AQ/AHQ、SCORES、MPS 反量化暫存、DMTP catch-up）只在 prefill 用到，卻四槽各一份。改成共用租借工作區（P1）可省 **9.07 GiB**，decode 不變。
3. **權重可能在記憶體裡有兩份（H1，待證）**：GGUF 與 DMTP 以可寫 MAP_PRIVATE 映射再交給 GPU 常駐，可能被 copy-on-write 成匿名頁，同時檔案頁還留在 file cache。Q4 部署後系統 anonymous 69 GiB 是旁證。若成立，改 `PROT_READ, MAP_SHARED`（P2）可消除約 35–38 GiB 實體重複，對 H3 最有感。
4. **Trunk 被複製一份**：5.07 GiB 的 trunk 是 memcpy 進匿名 buffer，而多數 trunk 位元組本來就在專家 zero-copy 範圍內。改 zero-copy（P3）省約 4.5 GiB 匿名。
5. **KV 按 256K 全長配置**：短對話也佔滿。分頁 KV（P5）在 4 槽各 32K 時省 8.75 GiB（FP16）/ 3.72 GiB（Q4），滿 256K 時不省；能否把省下的空間保證給 H3 是政策問題（U-MM-2）。
6. **Q4 KV 已在任務開始前上線**（a67d38fc，省 5.75 GiB），但長上下文品質未驗；建議 R5 用品質閘門在 Q4 / K8V4 / Q8 間定案。

## 依效益排序（詳見 03）

| 順序 | 方案 | 4 槽預估節省 | 精度 | decode 速度 | 難度 |
|---|---|---|---|---|---|
| 1 | P2 映射改唯讀共享（先證 H1） | 實體最多 ~35–38 GiB（device 0） | 無損 | 不變 | 低 |
| 2 | P1 prefill 工作區租借（1 份） | 9.07 GiB | 無損 | 不變 | 中 |
| 3 | P3 trunk zero-copy | 匿名 ~4.5 GiB | 無損 | 不變 | 中 |
| 4 | P5 分頁 KV（按實際 token） | 0～8.75 GiB | 無損 | 待量（目標 <1%） | 高 |
| 5 | P4 DMTP 回滾歷史 8→2 | 0.71 GiB | 無損 | 不變 | 低 |
| 6 | P6 相同前綴共用 + COW | 視前綴，TTFT 大降 | 無損 | 不變 | 高 |
| 7 | P7 工作區 Heap 別名 | ~1.5 GiB | 無損 | 待量 | 中高 |
| — | Q1 Q4_0（已部署）/ Q2 K8V4 / Q3 Q8_0 | 5.75 / 4.75 / 3.75 GiB | 有誤差 | 待量 | 已有 / 中 / 中 |

預估組合：Q4 + P1 + P4 約 **49.3 GiB**；再加 P3 約 46 GiB；再加 P5 且 4 槽各 32K 約 43 GiB（device allocation，皆為估計）。

## 文件

- `01_SOURCE_AUDIT.zh-TW.md`：上游與本地原始碼、官方參數、CUDA 可借鏡功能
- `02_BUFFER_LEDGER.zh-TW.md`：逐 buffer 帳本、生命週期、重複配置、H1、量測口徑
- `03_OPTIONS_RANKED.zh-TW.md`：所有方案的狀態、節省、速度、精度、難度與 Director/Monitor/Reclaim 整合
- `04_MEASUREMENT_MATRIX.zh-TW.md`：單/雙/四路 × 空閒/32K/128K/256K 實測矩陣與欄位
- `05_R1_R5_PLAN.zh-TW.md`：R1～R5 實作與驗收、使用者閘門 U-MM-1..4
- `nano_mem_ledger.py`：帳本計算器（`--check` 對帳、`--plan` 方案節省、`--buffers` 逐 buffer）

## 限制

- GitHub Issues/PR 網頁本環境讀不到（robots），上游調研以 git 歷史、最近 40 個 PR head 與原始碼為準。
- 共享部分約 2.6 GiB 的拆分、所有實體佔用與 H1 都是推論，R1 實機量測前不得當成結果。
- 雲端環境無 Mac、無 Metal，本輪沒有任何 build；只有 Python 帳本計算。
