# Nano-95B R0：第二台 128 GB Mac Studio 部署 NemoChonk-Nano-95B-A7B 無審查版的準備研究

狀態：**R0 研究完成，裝置端全部 NOT_VERIFIED**（無 Mac、無權重下載、HF 主機在研究環境被封鎖）。
分支：`liuxb99/strata` `research/nano-95b-r0`（自 main `3066cd0` 分出，main 未動）。日期 2026-12-23。

標記：**PASS** = 在本環境實際跑過；**FAIL** = 由原始碼或證據確定不成立；**NOT_VERIFIED** = 未實測；**ESTIMATE** = 理論估算，不是實測。

---

## 0. 一句話結論

唯一首選量化：**MXFP4_MOE**（Xylolabs Uncensored，53.38 GB，Mean KL 0.04279、Top-1 91.78%）。
但它**今天不能直接在 Strata 原生 Metal 引擎上跑**：上游 Metal 的 GGUF 載入器不收 MXFP4（ggml type 39），也只讀單一檔案，而 MXFP4_MOE 是兩段分割檔。需要 R1 引擎改動（GGUF MXFP4 → 既有 planar MXFP4 codec 的無損重排，參考實作與測試已在本分支）。三個候選檔中，沒有一個能在不改引擎的情況下確定可載入。

---

## 1. 上游與我方版本核對（PASS，2026-12-23 17:56 UTC 讀取）

| 項目 | Niko1221/Strata | liuxb99/strata |
|---|---|---|
| main | `112694e6c55b` (2026-12-23 18:12 +0100) | `3066cd015288` (2026-12-23 11:49 UTC) |
| 產品／引擎版本 | 0.2.40 / engine 0.1.91（CMake 0.1.92） | 0.2.29 / engine 0.1.74（CMake 0.1.77） |
| 最新 release tag | `v0.2.40` → `715c2c3b` | 無 release |
| 共同基點 | `c6957016`（0.2.29 release stamp, 2026-12-08） | 同 |
| 基點後 commit 數 | 1,726 | 50（Monitor／記憶體回收／零重複 KV 研究） |
| NemoChonk | 完整（CUDA ncx、HIP、SYCL、Metal） | **無** |

- 我方 50 個 commit 改了 49 個檔案；其中 17 個檔案上游也改過。試合併（`git merge --no-commit upstream/main`）：**12 個檔案衝突、約 1,386 行衝突區**，清單在 `upstream-merge-conflicts.txt`。
- 衝突核心是同一個問題的兩種解法：我方 R21 的「零重複 KV」（`QsaKvBacking::CheckedNativeBorrowed`，opt-in，已在 8080 實機觀測 120 樣本）對上上游的 `SharedKvSessionConfig` 以及「Metal 上 session 只放 metadata、KV 由 Window 擁有」的重寫。兩者不能機械合併，需要在 Mac 上重建、重跑 R21 驗收。
- 決定：R0 **不做完整合併**（無法在 Linux 驗證 Metal，未驗證的衝突解法不該進任何部署線）。改為把上游 NemoChonk Metal 引擎**原封不動**匯入本分支（見 §6），Qwen 路徑與 Monitor、回收、四路、長上下文程式碼一位元組都沒動。

## 2. strata-nemochonk 原生引擎與 Metal 實作（依原始碼，PASS 為「讀過碼」）

上游的 Nano 在 Mac 上是**獨立程式** `strata-nemochonk-metal`（`engine/src/nemochonk/pack/metal/nc_engine.mm`，4,288 行 + `nc_kernels.metal` 5,504 行，Metal 4 / AIR v28）。與我方 8080 的 Qwen 引擎完全分開。

| 能力 | 上游 Metal 引擎（112694e） | 依據 |
|---|---|---|
| 模型格式 | `.strata` v1.2/v3.1 pack；另有實驗性 GGUF 載入（看檔頭 `GGUF` 魔數） | `nc_engine.mm` L905-914 |
| 官方啟動器對 GGUF | **拒絕**：「NemoChonk GGUF files are not supported by the shipped NemoChonk engine」 | `nemochonk_family.GGUF_UNSUPPORTED_WORDS`、`adopt.py` |
| GGUF 接受的 dtype | 只有 11 種：F32、BF16、Q8_0、Q4_K、IQ4_XS、IQ3_S、IQ3_XXS、IQ2_S、IQ2_XS、IQ2_XXS、IQ1_M | `gguf_type_to_metal_code()` |
| GGUF 拒絕的 dtype | **MXFP4、Q3_K、Q5_K、Q6_K、F16、Q2_K** 等；任一 tensor 不在清單即整檔失敗 | 同上，L435 |
| 分割 GGUF | 不支援（只 mmap 一個檔） | L905-914 |
| 並行 | **單路**（無 slot 概念；`PARALLEL_MAX = 1`） | `nemochonk_family.py` |
| HTTP | 無；只講 serve 的行協定（GEN/STOP），OpenAI API 由 `serve/server.py` 提供 | `nemochonk_kind.py` |
| 視覺 | **無**（「pictures are not on the Mac yet」） | `METAL_NO_PICTURES_WORDS` |
| KV | 8 個 DSA 層 × FP16（K 256 + V 256 + indexer 128）= 10,240 B/token；256K 約 2.5 GiB | `alloc_scratch()` |
| 前綴重用 | 有：只保留「上一個請求」的狀態，同前綴只讀新 token（單一對話快取） | L3660 註解 |
| 分塊 prefill | 有：`NC_TMAX`（預設 4096）就是 prefill 區塊，scratch 隨之縮放 | `alloc_scratch()` |
| 專家記憶體 | GGUF 專家 = 檔案 zero-copy mmap；IQ 系可在 UMA 餘量內無損重排成較快格式（`NC_REPACK`） | L690-870 |
| DMTP-5 推測解碼 | `--spec-pack DMTP5.strata`，Mac 預設開；**只對 greedy 請求**，輸出與純 greedy 相同；GGUF 主模型也走得到 | L2775-2800、`DEFAULT_DMTP5_METAL` |
| 上游 M5 Max 實測（上游自述，我方未重現） | Compact serve 66-68 → 73-79.5 tok/s（開 DMTP5）；Ultra +11-17%；Ultra 峰值 54-57 GiB | `nemochonk_family.py` 註解 |

## 3. 三個量化檔（模型卡 PASS；檔頭 NOT_VERIFIED）

模型卡（Xylolabs repo，最新 commit `0dca8e7`）：

| 量化 | 大小 | bpw | Mean KL | Top-1 | 7 題答題 | 檔案形式 |
|---|---:|---:|---:|---:|---|---|
| MXFP4_MOE | 53.38 GB | 4.49 | 0.04279 | 91.78% | 7/7 | 2 段分割 |
| Q3_K_XL | 45.53 GB | 3.83 | 0.06522 | 89.81% | 7/7 | 2 段分割 |
| IQ3_XXS | 40.60 GB | 3.41 | 0.09622 | 87.75% | 7/7 | 單檔，SHA-256 `2d9689e4…5c1c3c` |

- 卡上寫：路由專家從原生 MXFP4 到 IQ1_S；「attention、SSM、latent projection、embedding 保持 Q8_0 到 Q5_K」。KL 以 160×512 token 對 MXFP4+BF16 參考量測；4.5 bpw 以下只做 7 題與 5 題 sanity。
- 卡上沒寫：去審查方法、改了哪些層、chat template、tool calling 評測、MTP／mmproj。
- **GGUF metadata 與 tensor types：NOT_VERIFIED。** 研究環境連 `huggingface.co` 被代理拒絕（403），無法做 HTTP Range 讀檔頭；網頁摘要工具也拿不到 tensor 清單。已寫 `tools/nano95b/gguf_header_probe.py`：只讀檔頭（預設前 8 MiB，必要時加倍），列出全部 KV、chat template 雜湊、dtype 分布（專家／主幹）、分割數、必要 tensor 名稱，並直接判定能否被上游 Metal 載入器接受。合成檔測試 6/6 PASS。在任何能連 HF 的機器跑一次（不下載權重）即可補上原始證據。

依原始碼的相容性判定（等檔頭確認）：

| 量化 | 上游 Metal 能否載入 | 理由 |
|---|---|---|
| MXFP4_MOE | **FAIL（依碼）** | 專家是 MXFP4（type 39），載入器拒收；且為分割檔 |
| Q3_K_XL | **FAIL（依碼）** | 含 Q3_K（Metal 任何路徑都沒有 Q3_K 核心）；分割檔 |
| IQ3_XXS | **可能 FAIL** | 專家 IQ3_XXS 有核心；但卡上說主幹到 Q5_K，Q5_K/Q6_K 不在清單。探測腳本說 PASS 才算 |

### 速度與精度的取捨（ESTIMATE）

Nano 每個 token 讀的位元組主要來自**主幹**而不是專家：10/512 個專家只約 1.76B 參數，主幹（不含 embedding 查表）約 4.8B 參數。估算每 token 讀取量：MXFP4_MOE 約 5.6 GB、IQ3_XXS 約 5.9 GB（若其主幹比 Q8_0 大）、Q3_K_XL 約 6.6 GB。以上游 Compact 66-68 tok/s 校正的有效頻寬（約 348 GB/s，ESTIMATE）推得單路 decode 約 62 / 59 / 53 tok/s。也就是說**把專家壓到 3 bit 幾乎不會變快，只省記憶體**，而 KL 變成兩倍以上。128 GB 機器記憶體不是單路瓶頸，所以精度優先。

## 4. 無審查權重 × Strata 各元件相容性

| 元件 | 判定 | 說明 |
|---|---|---|
| 架構／tensor 命名 | NOT_VERIFIED | 都是 llama.cpp `nemochonk` 架構（PR #35025/#35028），探測腳本會核對 Metal 載入器查找的每一個 tensor 名稱 |
| Tekken v15 tokenizer | NOT_VERIFIED | Strata serve 用自己的 `tokenizer/`（pinned SHA）；需比對 GGUF 內嵌 tokenizer 與 tekken.json 一致 |
| chat template | NOT_VERIFIED | Strata 端用 pack 的 `chat_template.jinja`（3,117 B）；微調若改了模板要以檔頭 `tokenizer.chat_template` 為準 |
| Tool calling | NOT_VERIFIED | 解析在 serve（`nemochonk_dialect.py`，[TOOL_CALLS]/[ARGS]/[CALL_ID]），與權重無關；但微調後的「會不會正確呼叫」沒有任何評測。`toolcall_suite.py` 是到貨後第一個關卡 |
| DMTP-5 | NOT_VERIFIED | 輸出無損（greedy 驗證），但草稿器來自原版模型，接受率可能下降；且只對 temperature 0 生效，模型卡建議 temperature 1.0 |
| Vision（Pixtral） | **FAIL（Mac）** | 上游 Metal 引擎不讀圖；Xylolabs repo 也沒有 mmproj。CUDA 路徑有 Vision，Mac 沒有 |
| 去審查安全行為 | NOT_VERIFIED | 模型卡未記錄 |

## 5. 128 GB 記憶體預算（全部 ESTIMATE，工具：`tools/nano95b/memory_budget.py`）

假設：ctx 262,144；`NC_TMAX` 4096；FP16 KV；開 DMTP5；系統保留 16 GiB（macOS、Hermes、Monitor、Tailscale 等，到貨後實測）。公式取自 `nc_engine.mm` 的配置程式碼。上游自述 Ultra 峰值 54-57 GiB，本工具算 Ultra 單路 56.9 GiB，大致吻合。

| MXFP4_MOE | 專家 | 主幹 | KV/路 | scratch/路 | 合計 | 剩餘 | 單路 tok/s | 總 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 單路（今天的引擎形態） | 44.6 | 5.1 | 2.5 | 5.1 | **59.4** | 52.6 | ~62 | ~62 |
| 雙路＝兩個行程共用 mmap | 44.6 | 5.1×2 | 2.5×2 | 5.1×2 | 73.1 | 38.9 | ~31 | ~62 |
| 四路＝四個行程 | 44.6 | 5.1×4 | 2.5×4 | 5.1×4 | 100.6 | 11.4 | ~16 | ~62 |
| 四路＝引擎內批次（R2，不存在） | 44.6 | 5.1 | 2.5×4 | ~8.9 | 70.7 | 41.3 | — | ~165（只算頻寬） |

`NC_TMAX=1024` 時 scratch 從 5.1 降到 1.5 GiB/路，四行程合計 86.2 GiB。

重點：
- **四個行程放得進記憶體，但總吞吐不會變多**：每路各自重讀整個主幹，頻寬被平分。要四路 Hermes 有意義，需要引擎內批次（R2）。
- MXFP4 經 R1 重排後專家是私有記憶體（不再共用檔案頁），只適合單行程＋R2 批次的路線。
- Metal 單一 buffer 上限（`maxBufferLength` 約 RAM 的 0.585-0.63）與 working set（約 0.78-0.84）是上游在 M5 Max 量到的；系統層 `iogpu.wired_limit_mb` 需到貨後讀值，**改它屬裝置設定，要你同意**。

## 6. 研究分支內容（PASS = 本環境測過）

| 路徑 | 內容 | 驗證 |
|---|---|---|
| `engine/src/nemochonk/pack/metal/*`、`nemochonk_file.cpp`、`include/strata/nemochonk/{abi,codecs,file}.hpp`、`NOTICE.md` | 上游 Metal 引擎原檔匯入（逐檔 cmp 相同，雜湊在 `UPSTREAM_IMPORT.md`） | 讀檔器 `nemochonk_file.cpp` 在 Linux g++ 編譯 PASS；Metal 建置 NOT_VERIFIED |
| `tools/nano95b/gguf_header_probe.py` | 只讀檔頭的 GGUF 探測＋Metal 相容判定 | 6/6 PASS |
| `tools/nano95b/memory_budget.py` | 單／雙／四路、行程或批次的記憶體與頻寬估算 | 執行 PASS（輸出皆 ESTIMATE） |
| `tools/nano95b/mxfp4_gguf_to_planar.py` | R1 參考：GGUF MXFP4 區塊 → Metal planar MXFP4（nibble 重排，scale 原樣） | 200 組隨機列逐值相等 PASS |
| `tools/nano95b/acceptance/toolcall_suite.py` | 任何 OpenAI 相容端點的工具呼叫＋速度探針（嚴格判分） | mock PASS |
| `tools/nano95b/acceptance/score.py` | Hermes＋ONE 任務記錄評分與關卡 | 3/3 PASS |
| `tools/nano95b/deploy_mac2.sh` | 部署配方：預設只印計畫；分段 preflight/build/download/merge/probe/start/health/stop/rollback | 語法 PASS；8080 防呆 PASS；其餘 NOT_VERIFIED |

## 7. 同框架驗收方案（Nano vs Qwen4 35B IQ4_XS vs Muse 1.1）

同一個 Hermes 版本、同一套工具、同一批 ONE 真實任務、同一台機器形態，每個模型各跑 3 輪；基線是 Qwen4 35B IQ4_XS。

1. **任務集**（凍結在 `liuxb99/one` 某個 SHA）：
   - 修錯 12 題：從 ONE 已知缺陷回放（如 txn recover、Helmert FMA 註解、comparator 假 PASS、DWG 讀檔預算），每題有**隱藏驗收測試**，代理看不到。
   - 新功能 6 題、重構 4 題、長程任務 4 題（每題 ≥ 60 分鐘、跨 3 個以上檔案、需中途讀測試輸出自我修正）。
   - 審美 12 題：UI 截圖、網頁、人物、圖片、影片分鏡各 2-3 題；**Nano 在 Mac 上沒有 Vision，這一類對 Nano 記為 NOT_VERIFIED**，除非決定外掛視覺模型。
2. **每次嘗試記錄**（`score.py` 欄位）：代理宣稱 PASS/FAIL、隱藏測試、全套回歸、工具呼叫數與有效數、根因分數（盲評 0/1/2）、是否自主完成、分鐘數、是否崩潰、prefill/decode tok/s、峰值記憶體、路數。
3. **指標**：首次修復率、最終成功率、工具呼叫正確率、根因平均、自主率、**假 PASS 次數**、回歸率、長程成功率、崩潰率、每小時解題數、審美盲評、速度與記憶體中位數。
4. **關卡（不降低既有標準）**：假 PASS 必須 0；首次修復率不得低於基線 5 個百分點以上；最終成功率、長程成功率不得低於基線；回歸率不得高於基線；工具呼叫正確率不得低於基線 1 個百分點以上。任何一項 FAIL 則整體 FAIL；缺資料就是 NOT_VERIFIED，不算 PASS。
5. **效能**：`toolcall_suite.py` 先跑（5 題 × 3 輪，必須 100%）；再以 4K/32K/128K/256K prompt 量 prefill、decode、TTFT、峰值記憶體；並行測 1/2/4 路（Nano 今天只能多行程）。
6. **執行順序**：Mac #2 到貨 → `deploy_mac2.sh preflight` → build → 下載（你同意後）→ probe → start → `toolcall_suite` → 任務集。Qwen4 基線用同一台 Mac #2 的獨立 Strata 安裝跑，不碰 Mac #1 的 8080。

## 8. 推薦與部署配方

**唯一首選：MXFP4_MOE。** 理由：KL 最低（0.043，IQ3_XXS 的 0.45 倍）、Top-1 最高；專家是 Metal 既有核心已支援的 MXFP4 數值格式，只差 GGUF 區塊排列；估算速度與 IQ3_XXS 相差不到 5%；單路 256K 約 59 GiB，128 GB 綽綽有餘。

到貨前必須完成（R1，未完成前不得宣稱可部署）：
1. Metal 載入器接 ggml type 39：載入時把 MXFP4 區塊用 `mxfp4_gguf_to_planar.py` 的規則重排成 codec 9 的 plane0＋scale plane（無損，e=0 的區塊差 < 4e-38）。以參考程式產生的測試向量做核心比對。
2. 主幹若含 Q5_K/Q6_K（llama.cpp 的 MXFP4_MOE 預設主幹為 Q8_0，需探測確認）：新增 Metal 解碼核心；不採用「載入時轉 Q8_0」，因為那不是無損，必須另測 KL。
3. `llama-gguf-split --merge` 合成單檔，或讓載入器支援 `split.count`。
4. 以 `gguf_header_probe.py` 取得三檔真實檔頭，回填本報告。

**下載清單（現在禁止下載，只列）**：
- 模型：Xylolabs `MXFP4_MOE/` 兩段（名稱、大小、SHA-256 以 repo 的 `MANIFEST` 為準，下載時核對）。
- `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` @ `d3b31049`：`tokenizer/` 五個檔（SHA 已 pin 在腳本）與 `NemoChonk-Nano-95B-A7B-DMTP5.strata`（1,075,544,064 B，`af6e0322…aa86a`）。
- 對照用（原版、非無審查，官方支援）：`NemoChonk-Nano-95B-A7B-Ultra.strata`（50,699,124,736 B，`ee07f145…eb1c`）。

**啟動參數**（`deploy_mac2.sh start` 產生的 run config）：`strata-nemochonk-metal --serve --model <merged.gguf> --ctx 262144 --spec-pack DMTP5.strata`，前面由 `serve/server.py --engine strata --host 127.0.0.1 --port 8090` 提供 OpenAI API。

**回滾**：`deploy_mac2.sh rollback` = SIGTERM 等 60 秒（不 SIGKILL）＋把 `~/StrataNano` 整個移到旁邊；腳本從不寫入其他位置、不用 8080、不動 launchd。

## 9. 到貨前做不完、到貨後才能驗的（NOT_VERIFIED）

- 三個 GGUF 的真實 dtype、tensor 名稱、chat template、tokenizer（只要能連 HF 即可，不必等 Mac）。
- R1 Metal 改動的建置與數值（需 Mac）；`strata-nemochonk-metal` 在 Mac #2 的建置。
- 實際記憶體、wired limit、decode/prefill 速度、DMTP5 接受率、256K 穩定性。
- 去審查權重的工具呼叫正確率、Hermes＋ONE 任務成績、假 PASS 率。
- 多行程共用 mmap 是否真的只占一份實體頁。

## 10. 需要你決定的事

1. 研究環境無法連 HF：要不要讓我在 Mac #1 上跑 `gguf_header_probe.py`（只讀三個檔頭各幾 MB，不下載權重、不碰 8080），或改在別台能連 HF 的機器跑？
2. R1（Metal 吃 GGUF MXFP4）可以開工嗎？它只在研究分支、到 Mac #2 驗證前不進 main。
3. 四路 Hermes：接受「Nano 先單路，四路要等引擎內批次 R2」？還是先用四行程（記憶體夠，但總吞吐不增加）？
4. 審美評審：Mac 版 Nano 沒有 Vision。要外掛另一個視覺模型（例如 Mac #1 的 Qwen 視覺），還是等上游 Metal Vision？
5. 到貨當天若 R1 未完成：要不要先跑官方支援的原版 Ultra（非無審查）做基準？
6. 完整合併上游 0.2.40 進我方主線（12 檔衝突，涉及 R21 零重複 KV）要另開一輪並在 Mac #1 停機窗口驗收，還是暫不合併？
