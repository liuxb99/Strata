# R4：溫度取樣下的正確推測解碼、GPU 取樣與 CPU/GPU 管線

> 範圍：原始碼審查、理論、隔離原型（Linux CPU）。未載入模型、未使用 Mac GPU。
> 標記：**[原始碼]**、**[模型]**（`tools/nano_sampling_model.py`）、**[原型]**（`proto/test_nc_sample_exact.cpp`）、**[待測]**。

## 0. 結論

1. **[原始碼]** 現在溫度取樣（temperature>0）的請求完全不用 DMTP（`nc_engine.mm:4234` `use_spec` 要求 `greedy`），而且每個 token 都是「編碼→commit→等 GPU→CPU 全詞表取樣」串行（4430-4446），沒有 greedy 那種兩段管線（4322-4352）。CPU 取樣每 token 配一個 262,144 個 int 的陣列並對全詞表做 `partial_sort`（3974-3976）。
2. **正確做法：Target Direct Sample Match（TDSM）**。verify 的每一列用與一般取樣**同一個取樣器、同一條 RNG**抽樣；抽到的就是輸出，若等於 draft 才繼續下一列，否則停。每個輸出 token 都是從目標分布正確抽出，所以**分布精確**；若 verify logits 與單列解碼逐位元相同，輸出序列還會與一般取樣**逐 token 相同**。這不是用 greedy 冒充取樣。**[原型]** toy 模型 3 種溫度 × 300 條序列 × 64 token 全部與一般取樣相同。
3. **GPU 取樣，逐位元不變**：GPU 只負責「挑出一個保證包含所有可能被保留者的候選超集合」，CPU 對這幾百～幾千個候選跑**與現行完全相同的 double 運算與 RNG**，再用一個便宜的檢查證明超集合足夠，否則退回全掃描。**[原型]** 960 列、8 種設定（含 top_k、top_p、min_p、相同值並列）全部與現行 `sample_token` 選出同一 token、RNG 狀態相同、0 次退回；同一台 Linux CPU 上主機時間 1.88 ms → 0.10 ms。
4. **[原始碼] R4-F1 不能直接搬上游取樣器**：上游 CUDA `ncx_sample_cands` 候選池 512、top_p 在「整個池」正規化後累加；Metal 現行候選池 2048、top_p 在「min_p 過濾後重新正規化」的集合上累加。兩者是不同分布定義。直接移植會悄悄改變使用者拿到的分布，所以原型保留 Metal 現行語意，只移植「GPU 篩候選」這個機制。
5. **[模型]** 溫度取樣一般解碼：今天約 71.5 tok/s（估）→ GPU 篩選＋事件管線約 79.6。TDSM DMTP5 k1：α_T=0.40 約 95、α_T=0.50 約 101.5 tok/s；損益兩平點 α_T≈0.18。α_T 是最大未知數，**可以用現有 greedy spec 的 verify logits 離線算出，不需新功能（X1）**。
6. **[原型]** 溫度高時，TDSM（draft 取 argmax）接受率會掉；用「draft 也抽樣＋拒絕取樣」可把接受率從 p(d) 提高到 Σmin(p,q)。toy 例 T=1.3：0.12 → 0.82，卡方檢定確認分布正確。代價是 draft 端要給出完整分布 q 與殘差抽樣，列為第二階段。
7. 管線：greedy spec 每輪也是完全同步（R0 S1）。最小修改是「**預先編碼所有接受長度的下一輪變體**」：k1 只有接受 0 或 1 兩種，GPU 跑本輪時 CPU 先把兩種下一輪 CB 編好，結果出來直接 commit 對的那一個，另一個丟棄。不改任何 kernel，藏掉每輪的編碼時間。

## 1. 現況（原始碼）

| 位置 | 內容 |
|---|---|
| 3945-3950 `SamplerCfg` | 預設 `temperature 0`、`top_p 1.0`、`min_p 0.005`、`top_k 0` |
| 3953-3962 `Rng` | xorshift64*，`uniform()` 取 53 位元 |
| 3965-4008 `sample_token` | temperature≤0：全詞表 argmax。否則：候選數 `top_k>0 ? min(top_k,4096) : 2048`；全詞表 `partial_sort`（值大者先，同值索引小者先）；double `exp((l−lmax)/T)`；min_p 相對第一名；top_p 在 min_p 後重新正規化；`r = u × ksum` 逆 CDF |
| 4234 | `use_spec` 必須 `greedy` |
| 4430-4446 | 取樣路徑：每 token `eng.run(1,...)`（3492，commit＋`waitUntilCompleted`）後 CPU 取樣 |
| 4322-4352 `run_plain` | greedy 路徑：兩段管線，GPU 端 argmax 直接寫下一步的 token |
| 3355-3412 `run_spec_round` | 每輪 1～4 個 `run_cb`（3437，每個都 commit＋wait）；adaptive D-cut 在 draft 之間同步讀 `PROXY_OUT` |

R4-F2（記錄，不改）：`top_k=0` 時候選池上限 2048，所以即使 `min_p=0`、`top_p=1`，目前也不是全詞表分布，第 2049 名以後機率為 0。這是現行行為，逐位元方案照樣保留。

## 2. TDSM：為什麼正確

設本輪前綴為 x，draft 為 d（MTP＋proxy draft head 的 argmax，確定性），verify 窗兩列 logits 為 ℓ₀（前綴 x）與 ℓ₁（前綴 x+d）。p̃ 表示經 temperature、top_k、min_p、top_p 截斷後的現行取樣分布。

1. 抽 y₀ ~ p̃(ℓ₀)，用 RNG 下一個 uniform。輸出 y₀。
2. 若 y₀ == d：ℓ₁ 的前綴正好是 x+y₀，抽 y₁ ~ p̃(ℓ₁)，用再下一個 uniform，輸出 y₁。
3. 若 y₀ ≠ d：ℓ₁ 作廢，`restore_state` 回滾一格，下一輪從 x+y₀ 開始。

每個輸出 token 都是在正確前綴下，用一個新的 uniform 從 p̃ 抽出，因此聯合分布與一般取樣完全相同；RNG 每輸出一個 token 用一個 uniform，與一般取樣消耗相同，所以只要 logits 逐位元相同，輸出序列也相同。

接受率：α_T = E[p̃_T(d)]。greedy α₀ = P(d = argmax) = 0.577 **[實測]**。溫度升高時 p̃ 變平，α_T 下降。

精度注意 **[原始碼]**：verify T=2 走 `nc_moe_fused_dedup*`，單列解碼走 `nc_moe_fused*`，程式碼不同，logits 可能有末位差。這只影響「逐 token 相同」，不影響「分布正確」：每列 logits 都是模型的有效 fp32 計算。greedy spec 目前宣稱與一般 greedy 相同（3935 註解），表示實務上差異小到不改 argmax **[待測：取樣時 CDF 邊界被推過的機率]**。

## 3. 拒絕取樣（第二階段）

若 draft 從自己的分布 q 抽 d，接受機率 min(1, p̃(d)/q(d))，拒絕時從 (p̃−q)₊ 正規化後抽樣，輸出分布精確為 p̃，接受率 Σ min(p̃, q)。TDSM 等於 q 是單點分布的特例。

| toy（24 詞表） | TDSM（argmax draft） | 拒絕取樣（抽樣 draft） | 卡方（23 自由度，99.9% 臨界 49.7） |
|---|---|---|---|
| T=0.4 | 0.306 | 0.711 | 11.1 |
| T=1.3 | 0.120 | 0.820 | 38.1 |

toy 數字只說明趨勢，不是 Nano 的接受率。Nano 需要額外處理：proxy draft head 只有 16,384＋512 列，q 在其餘詞上為 0，殘差 (p̃−q)₊ 在那些詞上就是 p̃，必須用全詞表候選；RNG 消耗與一般取樣不同，所以不再逐 token 相同，只保證分布精確。建議只在 X1 量出 α_T 偏低時才做。

## 4. 逐位元相同的 GPU 取樣

### 4.1 演算法

GPU（verify CB 或解碼 CB 結尾，每列一次）：
1. 列最大值：沿用 `nc_argmax1/2`。
2. 切點 cut = max(第 ncand 大的值, lmax + T·ln(min_p) − 1e-3)。第 ncand 大的值用直方圖 radix select（對 1 MiB 列做 2～3 次直方圖，**[模型]** 約 10 µs 級）。
3. 原子壓縮：所有 ℓ ≥ cut 的 (值, id) 寫入候選緩衝（上限 4096），同時對 ℓ < cut 的值做原子 max 得到 `excluded_max`。只比較 float，不做任何算術，所以候選集合是精確的。

CPU：
1. 依現行比較子（值大者先，同值索引小者先）排序候選。
2. 足夠性檢查：若候選數 ≥ ncand，前 ncand 名一定都在裡面；若少於 ncand，必須 `min_p>0` 且 `exp((excluded_max − lmax)/T) < min_p`（與現行完全相同的 double 算式），代表第一個沒選到的值本來就會被 min_p 剔除。任何一項不成立就退回現行全掃描。
3. 對候選跑與 `sample_token` 相同的 double 運算與 RNG。

為什麼逐位元相同：候選集合是全詞表依同一比較子排序後的前綴；p、min_p、top_p、ksum、r 的每一步都是同一序列的同一 double 運算；RNG 只呼叫一次 `uniform()`。

### 4.2 原型結果 **[原型]**

```
candidate sampler: 960 rows identical token and RNG state; fallback 0;
host ms/row on the same rows: full scan 1.878 vs candidates 0.096 (this Linux CPU, not M5)
bad-cut guard: fallback taken, token unchanged
```
- 設定涵蓋 T 0.3～2.0、top_p 0.8～1.0、min_p 0/1e-6/0.005/0.05、top_k 0/40/4096，logits 含單峰、多峰、平坦、64 個完全相同值。
- 故意刪掉候選（模擬切點算錯）時，檢查觸發退回，token 不變。
- 在 `-fsanitize=address,undefined` 下通過。

### 4.3 不採用的方案

全部在 GPU 上用 float 算機率與逆 CDF（G2）：可以讓取樣和 greedy 一樣在 GPU 上串接、零同步，但機率改用 float，u 落在 CDF 邊界附近約 1e-7 範圍時會選到相鄰 token，屬於**精確度變更**，列為關卡 U-PR-4，不作為預設。

## 5. CPU/GPU 管線

| 編號 | 做法 | 改動 | 收益 **[模型]** |
|---|---|---|---|
| P1 | 取樣解碼：下一步 CB 先 commit，開頭 `encodeWaitForEvent`；CPU 寫好 token 後 `signal` | 只改主機 | 每 token 藏掉編碼時間；約 76.6 → 79.6 tok/s |
| P2 | spec 每輪「預編碼所有接受長度變體」（k1 兩種），結果出來 commit 對的、丟棄另一個 | 只改主機 | 每輪約 −0.5 ms（假設編碼 0.5 ms）：107.7 → 約 111 tok/s |
| P3 | adaptive D-cut 改成 GPU 端判定（間接 dispatch，cut 時 grid=0），整輪一個 CB | 中 | k2/k3 每輪省 1～2 次同步 |
| P4 | 等待改 spin＋GPU keep-alive（Qwen4 `mtl_rt.mm` 79-89、1199-1208） | 小 | R0 M3，降低每次完成通知延遲 |
| P5 | 合併小 dispatch：verify 尾端 argmax 對＋copy_rows、flush_ctx＋restore | 小 | 約 10 個 dispatch，量級 0.05 ms（估） |

P2 範例（k1）：本輪送出後，CPU 立刻編兩個 CB：A＝接受 0（restore 一格，從 pos+1 開始），B＝接受 1（從 pos+2 開始）。token 值是 buffer 內容，可在 commit 前才寫入，所以溫度取樣也適用。

## 6. 速度模型 **[模型]**

| 路徑 | tok/s |
|---|---|
| greedy 一般（實測錨點） | 81.1 |
| 取樣一般，今天（同步、全掃描） | 71.5 |
| 取樣一般，GPU 篩選、仍同步 | 76.6 |
| 取樣一般，GPU 篩選＋P1 事件管線 | 79.6 |
| 取樣 TDSM k1，α_T=0.30 / 0.40 / 0.50 / 0.577 | 88.0 / 94.7 / 101.5 / 106.7 |
| 同上＋P2（每輪 −0.8 ms） | 93.0 / 100.1 / 107.3 / 112.8 |

假設：編碼 0.5 ms、完成通知 0.15 ms、M5 上全掃描 1.0 ms、候選 0.05 ms，全部待測。

## 7. 實測設計（交小豆）

| 編號 | 方法 | 產出 |
|---|---|---|
| S0 | 取樣請求開 `NC_SERVE_STATS` 類計時：每 token 編碼、wait、`sample_token` 時間 | 取代模型裡的 E、W、S |
| X1 | **不改功能**：greedy spec 跑時把每輪 verify row 0 的 logits 與 draft id 存檔（研究分支），離線對 T=0.3/0.7/1.0 與現行 min_p/top_p 算 E[p̃_T(d)] | α_T 曲線，決定 TDSM 值不值得做 |
| X2 | 研究分支實作 GPU 篩選＋原型的主機函式；同 seed 跑 1000 token，與現行逐 token 比對 | 必須 1000/1000 相同 |
| X3 | TDSM 實作；同 seed 比對一般取樣 | 分布檢定（相同 prompt 多 seed 的首 token 直方圖）＋逐 token 相同率 |
| X4 | P2 預編碼變體 | 每輪時間與 GPU 閒置間隔（`GPUStartTime` 差） |

驗收門檻：X2 逐 token 100% 相同；X3 分布檢定通過（每個 prompt 1000 seed，卡方 p>0.001），逐 token 相同率 ≥99%（不同處只能在 verify 與單列 logits 有末位差時發生）。

## 8. 與 R3 的整合

溫度取樣槽在跨槽批次裡就是 verify 列或 plain 列，GPU 篩選每列一次，CPU 在同一次等待後處理全部列；RNG 每槽各自一條，互不影響。

## 9. 重現

```
python3 tools/nano_sampling_model.py --check
g++ -std=c++20 -O2 -Wall -Wextra -o /tmp/s proto/test_nc_sample_exact.cpp && /tmp/s
```
輸出存於 `sampling_model_output.txt`、`proto_sample_test_output.txt`。
