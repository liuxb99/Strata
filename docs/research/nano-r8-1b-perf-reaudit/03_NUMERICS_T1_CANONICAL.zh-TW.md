# 03 數值：保留舊 T1、固定批次不變性、不增加權重讀取（Q3）

## 1. 原則：T1-canonical

**每一列的算式＝舊 T1 kernel 對那一列的算式**（同 lane 分工、同 K 順序、同 fma/乘加形式、同 simd_sum）。
權重在一個 tile／專家組內只解碼一次，再以相同算式套到每個成員列。結果：

- T1 與舊 T1 位元相同；
- 任何寬度、任何同批成員下，同一列結果相同（批次不變性）；
- 每一列也等於「逐 token 依序跑 T1」的結果 → **最大誤差 0**，取代 5.245e-6 門檻；
- DMTP verify 列＝一般解碼列，貪婪輸出與不開 DMTP 完全相同（今天 T2 verify 與 T1 有 452,888 位元差，X0 實測）。

這會改變今天部署中 T2～4 verify 的末位數值（變得與 T1 相同）。屬於數值定義變更，需要使用者同意（閘門 U-81B-1）。

## 2. 原始碼中的算式差異（d183c6d／50d7c0f）

| # | 位置 | 舊 T1 | 批次路徑 | 會不會改位元 |
|---|---|---|---|---|
| A1 | 路由專家 stage1（R=fr1=4） | `nc_dot4_t`：`acc = fma(s, dot(wa,a)+dot(wb,b), acc)`（`nc_kernels.metal:5250-5263`） | `nc_dot4_multi_k` 非 S4 分支：`acc += s*(dot+dot)`（`:1877-1895`） | 取決於編譯器是否收縮成 fma；`-fno-fast-math`（`build_mac.sh:62`）下不保證 → **改成明寫 fma，與 T1 相同** |
| A2 | 路由專家 stage2（R=fr2=2） | `nc_dot2_t`：`acc += s*(w0*a.x + w1*a.y + … + w7*b.w)` 8 項串列（`:1631-1648`） | `nc_dot2_multi_k`：`acc += s*(dot(w0a,a)+dot(w0b,b))`（`:1799-1838`，第 1833 行） | **會**（加法結合順序不同）；CPU 示意 64 個成員中 41 個不同 |
| A3 | GEMV／共享專家／稠密 FFN，寬度不是 NT 的倍數 | full 分支：`fma(d, dot+dot, acc)`（`:695-716`） | `!full` 落到通用分支：`nc_dec8t`＋`acc += s*(dot+dot)`（`:740-756`） | **會**；CPU 示意 512 列中 360 列不同；舊 T5～7、NT8 候選 T1～7 都會踩到 |
| A4 | DSA 注意力 split 數 | `nsplit = 32`（T==1） | `16`（T≥2）（`nc_engine.mm:2343`） | **會**（key 分段不同、merge 捨入不同）；CPU 示意 200 例中 171 例不同 |
| A5 | 稠密 FFN w1，T5～8 | `nc_gemv_q8_0_1`（fast_ded，`nc_engine.mm:2590-2596`） | `nc_gemv_act_gguf_8`（通用） | **會** |
| A6 | router | `nc_route2_norot`（`:2910-2944`） | `nc_route2_dedup`（`:2761-2853`） | 權重正規化都是 lane<10 的 simd_sum，推論相同；E5 確認 |

使用者回報「T2～4 與舊批次一致、T1 不一致、T6～8 第六列 7.629e-6」：A3 解釋 T1 與 T5～7；A2/A4 解釋為什麼舊 T2～4 本來就和 T1 不同（只是兩邊都用同一組批次算式所以彼此一致）。

## 3. 實作（不增加權重讀取）

| # | 修改 | 權重讀取 |
|---|---|---|
| N1 | Q8（及其他 fast codec）範本 NT＝1..8 全部實例化，host 一律用 `_<M>`；`nc_row_dot2_t` 的 `!full` 分支不再被 Q8 使用（K0） | 不變 |
| N2 | 路由專家分組 kernel：stage1 每個成員用 `nc_dot4_t` 的 fma 形式；stage2 每個成員用 `nc_dot2_t` 的 8 項串列形式。抽成兩個共用 inline 函式 `nc_acc4_fma(...)`、`nc_acc2_chain8(...)`，T1 kernel 與分組 kernel 都呼叫同一個函式 | 權重每 sb 解碼一次，套到 1..4 個成員；不變 |
| N3 | 共享專家移出路由 kernel（K2），用 K1 的 RB kernel（算式＝`nc_row_dot2_t<Q8,1>` full 分支） | 不變 |
| N4 | 注意力每列 `nsplit=32`；`PACC` 索引 `(t*nsplit+s)*16+h`，容量 8192 → t·nsplit ≤ 512，T8×32＝256 可行（`nc_kernels.metal:2615-2640`、`nc_engine.mm:2091`） | 不變（KV 讀取量不變，split 只改分段） |
| N5 | 稠密 FFN w1 在所有 T 用 `nc_gemv_q8_0_<M>`（`pad` 旗標做 relu2，與 T1 相同） | 不變 |

驗收：T1 對官方 metallib 舊 T1 logits SHA 相同；T1..8 每一列對「逐 token T1」位元相同（max abs 0）；同一列在不同寬度、不同同批成員下 SHA 相同。
任何一項失敗，用 04 的 E5 逐層二分找第一個分歧 kernel。

CPU 示意（`proto/test_canonical_rows.cpp`，`-ffp-contract=off`，dot 的硬體實作是假設）：只證明「改了哪個算式就會動位元、照抄 T1 算式就不動」，不是 Metal 的證明。
