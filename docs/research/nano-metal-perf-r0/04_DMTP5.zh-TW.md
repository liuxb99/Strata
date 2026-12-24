# 04 DMTP5：Draft、Verify、接受率、回滾與單路 >100 tok/s

## A. 現況（原始碼）

- 現役 `--draft-k 1`（`FINAL-RESULT` 與 R1 文件），程式預設 2（`nc_engine.mm:4767`），上限 3（`run_spec_round` 3356）。D-Cut（依 proxy 機率提早停）只在 `NC_MTP_DCUT>0` 且 k≥2 時啟用（3357）。
- 每回合（k1，無 D-Cut）在**一個** command buffer 內：flush proxy 動態列 → 視需要 restore GDP 狀態 → MTP catch-up（Tc=1 或 2 列）→ proxy draft head → verify forward T=2（含每列 argmax、GDP 歷史）→ commit → `waitUntilCompleted`（3359-3364、3437-3456）。
- 回滾：verify 時 `nc_gdp_step` 把每列之後的 GDP 狀態寫進 `RHIST/CHIST`（`nc_kernels.metal:2531-2539`）；拒絕時下一回合開頭用 `nc_restore_state`（`:3166-3185`）複製回來（約 31.6 MiB）。DSA KV 只是被下一列覆寫，不需回滾。
- 只有 greedy 請求會用 DMTP（`use_spec` 條件含 `greedy`，`nc_engine.mm:4234`）；取樣請求走同步單 token 路徑（4430-4446）。
- 啟動時校準 plain 與 spec 的單步時間，視窗內 tokens/round 低於損益點就退回 plain（4057-4096、4407-4411）。

## B. 成本模型（`tools/nano_perf_ledger.py` C 節）

以「verify 時間 ∝ 讀取位元組」並用 plain 81.12 tok/s 校準：

- verify T=2 = 12.33 ms × 1.131 = 13.95 ms。
- 實測 k1 回合 = (1+0.577)/107.7 = 14.64 ms → MTP＋draft head＋固定開銷 **約 0.70 ms**。
- 模型與實測吻合，表示 verify 時間幾乎全由「主幹讀一次＋專家多讀一列」決定，MTP 本身很便宜。

| 設定 | 每回合 token | 回合 ms | tok/s（模型） |
|---|---:|---:|---:|
| k1，α=0.577（現役） | 1.577 | 14.64 | 107.7（=實測） |
| k2，α₂=0.50 | 1.866 | 16.71 | 111.6 |
| k2，α₂=0.45 | 1.837 | 16.71 | 109.9 |
| k3，α₂=0.50、α₃=0.45 | 1.995 | 18.78 | 106.2 |
| k1，α=0.65 | 1.650 | 14.64 | 112.7 |
| k1，α=0.70 | 1.700 | 14.64 | 116.1 |
| k1，α=0.577，回合省 0.8 ms（S1） | 1.577 | 13.84 | 113.9 |
| k1，α=0.70，回合省 0.8 ms | 1.700 | 13.84 | 122.8 |

結論：**提高接受率與消除回合空轉比加大 k 更划算**。k2 只多 2～4%，且 α₂ 未量；k3 在此模型下反而變慢。

## C. S1：回合內 GPU 空轉（原始碼確認，效益待實測）

`run_cb` 先在 CPU 上把約 425 個 dispatch 全部編完才 commit。這段時間 GPU 沒事做；plain 路徑則是「GPU 跑第 g−1 步時 CPU 編第 g 步」。編碼成本以每 dispatch 1.5～3 µs 估約 0.6～1.3 ms/回合，加上 `waitUntilCompleted` 的睡眠喚醒。

修正（無損，同 kernel 同順序同 queue）：
1. 把一個回合拆成 3～4 個 CB：MTP＋draft 一個；verify forward 每約 10 個 block 一個；邊編邊 commit。同一個 queue 依序執行、tracked buffer 自動處理相依，結果位元相同。
2. 等待改成先忙等 `cb.status`（移植 Qwen4 `wait_spin`，`engine/metal/src/mtl_rt.mm:1199-1208`），預算可設 15 ms。
3. 量測：每回合記 `commit 時刻`、`GPUStartTime`、`GPUEndTime`、`等待返回時刻`；空轉 = 回合牆鐘 − GPU 忙碌時間。

## D. S3：proxy 草稿詞表覆蓋率（原始碼支持的假設）

- 草稿 token 只能從 proxy 詞表中選：16,384 個基底列（GGUF 時直接取 id 0..32767 中、先挑 id<5096 再補其他，`nc_engine.mm:2842-2873`）＋最近 prompt 384 個與回覆 128 個動態列（`PROXY_*` 2664-2669、`mtp_begin_request`/`mtp_note_tokens` 2925-2965）。proxy 2-bit 打分後再以精確 LM head 重算前 64 名（`nc_mtp_proxy_rescore`，`nc_kernels.metal:4039`）。
- 因此**目標 token 不在這 16,896 個 id 裡時，草稿必定失敗**。使用者以繁體中文為主；Tekken 詞表中中文詞片段的頻率序位未知，若大量落在 32K 以外，α 的上限會被這裡卡住。
- proxy 打分只讀 2-bit 碼（16,896×3072×2 bit ≈ 13 MB），把基底加倍到 32K 只多約 13 MB/草稿（約 0.03 ms），對回合成本可忽略；輸出不變（verify 精確）。
- 量測：verify 時記錄每列目標 token `g[m]` 是否在 `proxy_in_sub`，依語言（繁中、英文、程式碼）分開統計「詞表外比例」與 α。若繁中詞表外比例 >10%，就做基底擴充或依語言動態挑基底。

## E. S2：取樣請求沒有 DMTP、也沒有 pipeline（已確認缺陷）

- 取樣路徑每 token：同步 `eng.run(1,…)` → CPU `sample_token`：配置 262,144 個 int、對 2048 名做 partial_sort（`nc_engine.mm:3965-4008`）→ 下一步。GPU 還白算了 argmax（`want_argmax=true`）。
- 上游 CUDA 已有兩個可直接移植的做法：
  1. GPU 候選過濾：`ncx_sample_gpu_ptr`（`engine/src/nemochonk/ncx/ncx_serve.inc:345-388`）先在 GPU 找 argmax、用 min_p/溫度門檻挑候選，只把 ≤2048 個候選拷回 host 取樣。Metal 也可直接重用 `nc_dsa_topk` 的 radix select 取 top-2048（同樣以「值大者先、同值時索引小者先」選），CPU 端再用同一套排序，**取樣結果位元相同**。
  2. 「Target Direct Sample Match」（`ncx_serve.inc:828-835`、`ncx_spec2.inc:671` 附近）：verify 的每一列用與 plain 完全相同的取樣器與 RNG 序列各取一個 token，遇到第一個不同就停；輸出與 plain 取樣逐 token 相同，因此無損。
- 目前大多數 API 用戶端預設 temperature>0，這條路徑的影響可能大於 greedy；R1 先量現役 sampled tok/s 與 `sample_token` CPU 時間。

## F. S5：GDP 歷史與回滾（原始碼確認，收益以記憶體為主）

- verify T=2 時每回合寫 2 × 32 層 × 768 KB 歷史（約 50 MB）＋卷積歷史；拒絕時再複製 31.6 MiB。合計約佔回合位元組 1%。
- 最後一列的狀態本來就留在 live state，不必再寫歷史（可省 1/T）。
- 上游 CUDA「Milestone 4：zero ssm_hist」（`ncx_spec2.inc:16-32`）改為只存 verify 輸入、commit 時重算被接受前綴的狀態，省掉整個歷史緩衝。Metal 移植後每槽省 241.5 MiB（記憶體 R0 帳本），四槽約 0.94 GiB。

## G. 單路 >100 tok/s 的建議配置（依序實測）

1. 維持 k1、Q4 KV、IQ3、唯讀共享映射；先做 S1（拆 CB＋忙等）→ 目標回合 −0.5～0.8 ms。
2. 量 proxy 詞表覆蓋率（S3），必要時擴基底 → 目標 α +0.05～0.12。
3. 在 1、2 之後再量 k2（不開 D-Cut）與 k2＋D-Cut；只在實測勝過 k1 時才改預設。
4. 取樣請求加 GPU 候選過濾，再評估 Target Direct Sample Match。
5. 長上下文另外量（03 的 D1），256K 時 indexer/topk 可能讓 decode 掉 15～20%。
