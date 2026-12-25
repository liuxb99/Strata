# 2026-12-25 15:30 Mac Monitor 實體帳本與逐檔清點分離

現役 cb34bcf。Read-only GET /metrics?memory_ledger=1 確認同一 physical ledger 的 bytes：
total 137438953472 = free 14567424000 + wired 64469385216 + anonymous 33989820416 + compressed 5856935936 + file-backed 17705500672 + other 849887232。
換算 GiB：128 = 13.567 + 60.042 + 31.655 + 5.455 + 16.490 + 0.792（四捨五入）。128 - strict free = 114.433 GiB occupied including speculative. Swap 是磁碟，不加入物理帳。Pressure 1 / swapout 零增量。

另一次先前 Census v2 sample（age 200.8s）counted resident 53278375936 B=49.620 GiB，該次 census 開始時 File-backed 17705959424 B=16.490 GiB，差額 35572416512 B=33.129 GiB。這是不同記憶體視圖的非可加總差額，不能當成確定物理重疊量、確定 Wired 歸屬或可回收空間；mincore 可以同時看到 wired model pages，且 census scan 耗時、狀態 UNKNOWN、覆蓋不完整。精確每實體頁 owner partition NOT_VERIFIED。範圍 0–16.49 GiB 不是已確認可釋放。

最小 UI 修正：上方明顯列 total=occupied+strict free，只六個物理桶加總；下方改為 File residency by owner (non-additive)，列 census-start pageable bucket、counted residency、非加總差額及時間狀態，標記 unknown/估算、不得與實體帳本相加。受保護模型並不一定現役，欄位改為 protected or mapped。未變更 native census、reclaim、admission 或安全閘。修正既有 DOM mock 遺漏的 mon-native-weight-receipt（實際 HTML 已存在），不改原斷言。Node regression 含實機 counter replay，共 15/15 PASS。未部署，未變更 8080；精確逐檔物理映射仍需 owner manifest 與可驗的同步取樣，而不是將差額硬填到某桶。

## 15:33 使用者指正下方 System RAM
現役 terminal/serve/telemetry.py 實際定義 ram_used = psutil.virtual_memory().total - available；現機 psutil 7.2.2 Darwin source avail=inactive+free（後續回傳 free -= speculative）。15:30 的同一回應 System RAM 90.179 GiB，OS-estimated available 37.821 GiB，strict free 13.567 GiB。15:33 新實測 System RAM 91.522 /128、OS available 36.478、strict free13.306、差額23.172 GiB；inactive 約22.97 GiB + speculative 約0.214 GiB，採樣有先後。OS available 是潛在可重用頁面估計，不是保證空閒或可釋放實體容量。候選追加兩個獨立數值在上方；下方和 RAM 卡片顯示 OS-est. available，單位 GiB，角色明確。未修改 psutil、實體帳本、Reclaim 或 Director 准入；測試15/15，包括真實 90.179 計數、缺值及不合理總量。
