# Muse Metal readonly V3 獨立實機收據審查（2026-12-27）

## 範圍與來源

來源分支 `research/muse-metal-readonly-v3-20261227@b62e626f6866688bbe5b2a6876c1f4885348295c`；V3 narrow patch SHA256 a78191364120275b51e61ca12016685a7d38028d4482b54965bb22d8f60959f3；同一候選 binary SHA256 28e483003355c7e3656d4f4c5f55ee1f1cd8e6f8c3e1d9350e7ae48fa3c4ce23。主控已執行一次隔離 OFF→ON，L2 只讀原始收據並獨立重算，未重跑模型。所有數字為實測或明確標示由收據算出的差值。

同一組已下載 Unbound Q4_K_M 主模型、Q8_0 global/SWA KV、CPU Vision BF16 mmproj、4槽×262144配置、DFlash OFF、suffix0、repack0，唯一實驗旗標 GLIMMER_MMAP_WEIGHTS 0→1。主控來源守衛 bounded held-FD header SHA、dev/inode/size/mtime/ctime identity、每臂載入前 lsof無 holders、測後 identity/header；V3 native held shared flock和映射讀取前身份檢查。這是授權本機無其他寫入的短隔離試驗，不是對不合作 writer 的強制 immutability 保證。

## 實際記憶體

ON 原生回執：

- target matrices 418；mapped213；
- target_payload 20,118,372,352 B；mapped_payload 12,238,680,064 B (11.398159GiB，60.83335%)；copied_payload 7,879,692,288 B；加總完全相符；
- registered_span 12,242,206,720 B，page padding 3,526,656 B；兩臂 native Metal mem 19.68GiB，配置/註冊容量未降，不能把它當 resident memory。
- vmmap process footprint READY 18.9G→7.5G；after four 20.0G→8.6G；after vision 20.0G→8.6G。After-four dirty 19.8G→8.6G，total resident 20.3G→16.3G，mapped file resident 2432K→7.4G。vmmap 顯示值經工具自身四捨五入，process footprint、resident 和 whole-machine physical accounting 不等價，不交叉相加。

### 128GiB整機不重複對帳，單位GiB
每列 wired+anonymous+file-backed+compressed+free+residual=128；residual是未歸因差額，不強制歸類。每列 anonymous+file-backed=active+inactive+speculative 精確（bytes），因此 Inactive不是額外可再加總的物理分類。Available採 OS Free+Inactive。

| Arm / phase | Wired | Anonymous | File-backed | Compressed | Free | Residual | Inactive (overlap) | Available |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OFF pre |4.72856|30.48372|39.09477|5.80887|47.09256|0.79152|39.41968|86.51224|
| OFF ready |4.69078|49.76274|57.84680|5.80887|9.09929|0.79152|53.73578|62.83507|
| OFF after-four |24.21849|31.27052|57.76884|5.80887|8.14175|0.79152|44.48814|52.62990|
| OFF after-vision |24.19193|31.31033|57.77071|5.80885|8.12666|0.79152|44.52533|52.65199|
| ON pre |4.66982|30.57343|57.77235|5.80885|28.38403|0.79152|44.10716|72.49120|
| ON ready |4.54280|38.50269|57.76321|5.80885|20.59093|0.79152|51.24310|71.83403|
| ON after-four |24.21881|31.31956|46.36369|5.80882|19.49759|0.79152|49.87991|69.37750|
| ON after-vision |24.19408|31.35114|46.36389|5.80882|19.49055|0.79152|49.87302|69.36357|

After-four ON−OFF: Wired +0.00032、Anonymous +0.04904、File-backed −11.40515、Compressed −0.00005、Free +11.35583、residual不變；純分類移位不能解釋實際 Free 增加。Process footprint下降約11.4GiB、Free增加11.36GiB與 mapped payload11.398GiB在該對照點相符，支持去除 mapped 部分重複配置，不能說全部模型或每次固定節省。其餘約39.17% target payload仍走 copy。

Available +16.74760GiB 包含 Inactive +5.39177GiB，不等於純實體釋放。Prearm已不同：OFF→ON file-backed +18.67758、Free −18.70853、Available −14.02104，故對照含順序／warm cache因素。各自 pre→after-four Free −38.95081 vs −8.88644，不能直接將差30.06GiB當 mapped 實體節省。未清除系統快取。

## 輸出、速度與安全

- 相同四請求各256 completion tokens，合計1024；prompt token164/164/164/165，各回答 text 和 reasoning 完全一致、各自 key truth通過、finish length一致；peak active4，4-way advancing polls OFF51 / ON50。
- OFF e2e37.02379076 / ON37.96107501 tok/s，+2.53157%觀測值，僅一對、非穩定速度改善。Wall27.65789→26.97500s。
- Synthetic two-color Vision 兩臂 prompt227/completion72/reasoning51，回答及reasoning完全一致、紅藍 truth通過；5.02104→4.85842s。非廣泛 OCR或多圖。
- Startup10.11507→3.28633s，ON有warm cache，不能歸為zero-copy冷啟收益。
- 包含整輪及後續cost-off中止在內202筆 OS samples，pressure全1、swapouts同一計數135291360、Swap 4.186279GiB。既有 Muse正式配置恢復 PASS（主控收據），不是新V3部署。後續成本觀測 OFF stage 因缺engine_generated欄位的KeyError HOLD，沒有完整K7/K15實測，不能以此宣告adaptive成本驗收。

## 判定

**短隔離 target-only OFF/ON 記憶體、四路文字、單張簡圖 PASS。** V3工作成果應保留。正式部署仍 NOT_VERIFIED：ABBA/冷熱順序、四槽實際近256K、長穩、長篇品質、啟用DFlash（若適用）、高解析Vision及 H3共存；實際無其他writer的維護權限和源資產保護需持續。使用者已優先研究oMLX，本審查不安排新部署。無推論性能的穩定提升宣稱；不與其他引擎或權重比較。

## 原始收據 SHA256（本機只讀，無原始prompt、內容、私人可識別路徑或credential進Git）

- map-off.json 90260aba4d0fbb46d7a4a6c201d31ae33b6fae2fd158882d6813aa3e07d4094c
- map-on.json c3dc70d468b6fa61fdf6c7472eadf710629a79fc0a48a4e0a7e0b6327f366228
- map-comparison.json 7c6f67117e802c0054668e3b335f3b2e73abb1cf871d8c3d0ba2ae7fbb11512a
- result.json 91664eaa37e03e24f998138abcc3aafd38871362ea16984d75e4e2fedd1753e2
- samples.json ab883804411de60b9fadcc4e4ca08c9fa59b58684236cd4cff40e10b5a9808b7
- supervisor source 16c08dad76c1cbebde2ad6ae6cd92c7b28a3a7f641efd5580ba5474a0d990ced

此文件為審查者重算公開技術數值，無原始使用者請求或回應、無模型檔上傳、無main或正式服務改動。
