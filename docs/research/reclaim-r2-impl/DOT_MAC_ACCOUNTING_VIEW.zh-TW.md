# 2026-12-25 15:30 Mac Monitor 實體帳本與逐檔清點分離

現役 cb34bcf。Read-only GET /metrics?memory_ledger=1 確認同一 physical ledger 的 bytes：
total 137438953472 = free 14567424000 + wired 64469385216 + anonymous 33989820416 + compressed 5856935936 + file-backed 17705500672 + other 849887232。
換算 GiB：128 = 13.567 + 60.042 + 31.655 + 5.455 + 16.490 + 0.792（四捨五入）。128 - strict free = 114.433 GiB occupied including speculative. Swap 是磁碟，不加入物理帳。Pressure 1 / swapout 零增量。

另一次先前 Census v2 sample（age 200.8s）counted resident 53278375936 B=49.620 GiB，該次 census 開始時 File-backed 17705959424 B=16.490 GiB，差額 35572416512 B=33.129 GiB。這是不同記憶體視圖的非可加總差額，不能當成確定物理重疊量、確定 Wired 歸屬或可回收空間；mincore 可以同時看到 wired model pages，且 census scan 耗時、狀態 UNKNOWN、覆蓋不完整。精確每實體頁 owner partition NOT_VERIFIED。範圍 0–16.49 GiB 不是已確認可釋放。

最小 UI 修正：上方明顯列 total=occupied+strict free，只六個物理桶加總；下方改為 File residency by owner (non-additive)，列 census-start pageable bucket、counted residency、非加總差額及時間狀態，標記 unknown/估算、不得與實體帳本相加。受保護模型並不一定現役，欄位改為 protected or mapped。未變更 native census、reclaim、admission 或安全閘。修正既有 DOM mock 遺漏的 mon-native-weight-receipt（實際 HTML 已存在），不改原斷言。Node regression 含實機 counter replay，共 15/15 PASS。未部署，未變更 8080；精確逐檔物理映射仍需 owner manifest 與可驗的同步取樣，而不是將差額硬填到某桶。

## 15:33 使用者指正下方 System RAM
現役 terminal/serve/telemetry.py 實際定義 ram_used = psutil.virtual_memory().total - available；現機 psutil 7.2.2 Darwin source avail=inactive+free（後續回傳 free -= speculative）。15:30 的同一回應 System RAM 90.179 GiB，OS-estimated available 37.821 GiB，strict free 13.567 GiB。15:33 新實測 System RAM 91.522 /128、OS available 36.478、strict free13.306、差額23.172 GiB；inactive 約22.97 GiB + speculative 約0.214 GiB，採樣有先後。OS available 是潛在可重用頁面估計，不是保證空閒或可釋放實體容量。候選追加兩個獨立數值在上方；下方和 RAM 卡片顯示 OS-est. available，單位 GiB，角色明確。未修改 psutil、實體帳本、Reclaim 或 Director 准入；測試15/15，包括真實 90.179 計數、缺值及不合理總量。

## 15:37 同一採樣的重複對帳（使用者要求一致）

現役服務尚未切換。候選擴充既有 mac_memory_ledger.parse_ledger，保留 OS physical 六桶及 H3 原本安全機制；直接使用同一次 Darwin vm_stat 的 free + inactive + speculative 建立唯一 OS available / used，兩個 Monitor 區域優先讀同一 sample。物理帳式=total，pageable identity=anonymous+file-backed=active+inactive+speculative，OS used+available=total；任何缺值或不一致明確 NOT_VERIFIED，不用舊 telemetry 掩蓋新版帳本錯誤。Other 明示 residual，並非已找到各 owner。下方 System RAM 和上方 Available memory 使用相同快照及口徑；Physical free 是診斷而非第二種可用數字。

在實際 Mac 用既有 vm_stat + 候選 parser 每秒採 30 份原始計數，再獨立算 raw counters 交叉驗證。30/30 精確對帳；Swapouts 全為135268382。區間 GiB：
- OS available 37.3360–37.6949，中位 37.4807
- OS used 90.3051–90.6640
- Physical free 13.2470–13.2960
- Inactive 23.8537–24.1837
- Speculative 0.2150–0.2152
- Other residual 恆 0.7915
使用前一實機已核對的固定128 GiB總量；這次沙箱下 pressure/sysctl 不可讀，因此不宣稱這30份有壓力測值。只執行唯讀採樣，無回收、無服務變更。候選 Python ledger 6/6、Node 15/15。逐檔實體 owner 仍 NOT_VERIFIED；不把 OS availability 用作可保證回收量。此是統一 Monitor 口徑，而非擅自變動生產 H3 安全准入。
