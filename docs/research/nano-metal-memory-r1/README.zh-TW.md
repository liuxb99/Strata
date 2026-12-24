# Nano Metal Memory R1 — 原生唯讀共享權重 Zero-copy 實機證據

R0 基礎：`research/nano-metal-memory-r0-20261224@b8e53dd`。R1 從已驗收 Q4 KV 四槽版本 `e53b71a` 只新增 `NC_MAP_RO=1` 候選開關，預設行為不變。兩組用同一 native binary、同一 metallib、同一 IQ3 GGUF／DMTP5／BF16 mmproj、Q4_0 KV、4×256K、TMAX2048、REPACK0、draft k1、85 GiB cap。正式映射只讀 `PROT_READ/MAP_SHARED`；不修改原檔、不 purge、不另載第二套模型。控制器路徑隔離，配置正規化後除映射旗標及隔離路徑外完全一致。

## 17:31 核心實測

| 128 GiB 守恆分類 | A private RW 冷啟 idle | B shared RO 冷啟 idle |
|---|---:|---:|
| Strict Free | 0.448 GiB | **37.925 GiB** |
| Wired | 59.718 | 59.344 |
| Anonymous | 12.400 | 12.720 |
| File-backed | 49.119 | 11.695 |
| Compressed | 5.524 | 5.524 |
| Other | 0.792 | 0.792 |
| 金屬 device allocation（非實體加總項） | 59.076 GiB | 59.076 GiB |

Free 真實增加 **37.478 GiB**。原模型與 DMTP 原始檔 mincore 駐留頁數完全不變；映射保留相同完整虛擬範圍與 resident counts，原版主模型 dirty 35.456 GiB、DMTP 1.002 GiB，shared RO 兩者均為 0，share mode 從 COW 改成 shared，未清檔案快取。這是「獨立乾淨原檔頁＋GPU 所需私有髒頁」轉為同一檔案 backing 的直接 A/B 證據，不是縮減 Metal 配置容量。使用中 File-backed 頁落入 Wired 等系統實體分類是預期，不能把 mincore 和 Wired 相加。B 真實正常請求進行中仍有 36.723 GiB Free、兩權重 dirty=0。壓力正常、Swapout 零增量。

8 MiB 隔離 GPU NoCopy+residency fixture 兩 mapping：2,097,152 uint32 結果逐字相符、原檔 SHA 一致。原始計量值與區段帳本見 `physical-ab.json`；其中模型區域和 per-file mincore 是互相交疊的證據而非128GiB分類；份額不重複合計。所讀的程序帳本涵蓋464個可讀程序，229個不可讀，未歸因的個別系統頁不得虛報成精確歸屬。模型的逐物件驅動實體頁歸因並非完整可觀測。

## 驗收狀態（本次先提交成功核心）

* PASS：8MiB原生 GPU 相容性、同條件物理 A/B、B 真實使用中的實體釋放與零 dirty、A/B 四槽文字與Vision smoke。
* A DMTP 及32K已通過。B後續正式長文／DMTP／完整速度、較長期及 H3共存尚未全部驗證。現在 B 是試行現役，非已持久化正式最終版本。正式發布需完成獨立門檻；舊 Q4 配方、binary、launch 配置保留完整可回滾。
* 冷啟指新程序啟動，OS檔案快取未清；不冒稱冷磁碟。GPU使用率可量但頻寬計數器若不能取得列 NOT_VERIFIED。不混入 workspace、分頁KV、量化、新kernel 或任何R2–R5優化。
