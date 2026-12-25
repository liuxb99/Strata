# Nano MXFP4 P4 固定 k1 回滾歷史縮減 8→2

源自 232fbce47 的獨立 source patch，套入已驗收 S1/S2 @95f497ab4。唯一衝突的位置為 Engine 設定旗標，各自保留，不混合未驗 P1 或更改 Indexer。原始8列預設不變；`NC_DMTP_HISTORY_ROWS=2` 僅允許 pinned MXFP4、明確 --draft-k 1、clean --serve、有效 spec pack。使用既有 DMTP host/kernels 及四槽私有狀態。Source reviewer ACCEPT；CPU contract 31,656,455 項地址及狀態轉移檢查，七個合併候選原生 CLI 拒絕控制 rc2。Host binary dc6ed46a76786da7ec688bc3c33ea834f9a3583e3503b59e8849dff469c0d6ef，原 MSL 不變。

理論每槽 RHIST 201326592→50331648 B，CHIST 51904512→12976128 B，4槽合計 −759693312 B=0.70752 GiB。大 buffer 原本惰性頁分配；配置縮減≠永久 RAM 等量釋放。

## 四臂實際隔離 ABBA，2026-12-25

同一 candidate binary、S1/S2 ON、相同4×256K、Q4 KV、Q8 Vision、DMTP k1、NC_TMAX2048。只切換 history8/2，使用既有 NC_Q8_DTMP_TRACE=1。每臂4個同時 active 文字請求，5個完整訊息（含 Vision）SHA一致，文字全部正確、Vision 4217，每臂81/130 acceptance。每臂130逐輪完整 logits/HROWS/drafted/verified/accepted/GDP recurrent+conv state digest，加上 pos/Tc/Lm/depth/accepted/emitted 全部一致（按 request sequence 正規化，不把物理 slot/RID 當數值）。4臂 520 receipts，4份 canonical hash 皆 e27acd1a121fffebbcde1908734e2f04565064238b713d01e0e6c722053f3372。去敏矩陣 p4-matrix.json SHA256 12df0b5c22f678c725ec83d12d8e16d8825c66aee4f3b0431664515058ff4fc8。

| Arm | rows | READY Metal GiB | READY Free GiB | 短負載後 Free GiB |
|---|---:|---:|---:|---:|
| A0 |8|68.25052|16.755|16.076|
| B1 |2|67.54300|18.218|17.219|
| B2 |2|67.54300|18.222|17.211|
| A1 |8|68.25052|17.506|16.495|

249 系統採樣 pressure1、Swapout135268382 不變。配置實測減 759693312 B；短測物理 Free 有波動，B/A 中位 READY +1.09 GiB、短負載後 +0.93 GiB，不能歸因為逐頁永久釋放。Trace 會增加 CPU digest 成本，故不作速度/TTFT成績；不宣稱 full near256K、STOP/resume、長時間穩定、H3共存、全採樣分布完成。原正式 S1/S2 8080 完整恢復；P4 未正式啟用。

獨立 raw receipt reviewer：ACCEPT 限固定 k1 及本輪短負載。4個 RID group 14/28/36/52 rounds，每輪 pos=Lm+Tc、深度1、emitted1/2、accepted0/1；樣本20/20 API message SHA/usage/stop一致。B兩次 history RHIST 50,331,648 B、CHIST 12,976,128 B 每槽，配置減量一致；既有 S1/S2 的5,446,615,040 B來源頁釋放回執亦一致。已核明確 S1S2_8080_RESTORED。無全上下文與取消恢復證據；保留預設8列／回滾，正式啟用須依用戶當前授權。
