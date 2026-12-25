# 03 測試矩陣（全部待實機；雲端只驗證了工具本身）

共同規則：不改 main、不碰 8080 行程與設定、不下載模型或重新量化、權重只讀。研究引擎是**另起的短命行程**（無 `--serve`、無 port），每次啟動前過 `mac_guard.sh` 記憶體閘門（壓力等級 1、Swapouts 不增、可用 ≥ 24 GiB），執行中 8080 一忙就暫停、壓力升高就結束自己的行程；閘門不過的組別記為 `SKIPPED_MEMORY`，**不得強行執行**。引擎若自行把 ctx 減半（`stepping down context`）該組判 `INVALID`。

| 編號 | 問題 | 誰跑 | 做法 | 判讀 |
|---|---|---|---|---|
| **E0-UL7** | Hermes 實際接到哪個模型、端點、採樣、推理等級、max_tokens；萬字任務是一個請求還是多輪 | Hermes（UL7） | `python ul7_probe.py --out probe.json`（唯讀）；把 `docs/.../evidence/e0/ul7.json` 只放：model 名、temperature、top_p、min_p、top_k、seed、reasoning_effort、reasoning_budget、max_tokens、請求數、每次 prompt/completion token 數、finish_reason、歷史是否帶 reasoning_content。**不要**放位址、主機名、金鑰、使用者路徑 | 決定後續各組用哪一組「實際設定」；若端點不是 8080 Nano，本研究對 Strata 的部分降為參考 |
| **E0-Mac** | 8080 實際的 binary／metallib／MXFP4 MSL／GGUF SHA、`--ctx`、`--kv`、NC_* 環境、四槽 | 小豆 | `sh mac_preflight.sh OUT [--hash-weights]`（GET 與 ps，無 POST、無訊號） | 與 01 審查的 source（a8446f2 系列）比對；不同則重審 |
| **E0-meta** | GGUF 全部 metadata key 與各 tensor 型別（trunk 是否低位元） | 小豆 | `tools/gguf_meta.py`（只讀檔頭）對兩個分片 | 找出 Metal 未讀的 key；trunk 若為 ≤3 bit 列為設定風險 |
| **E1Q** ★ | **原生運算正確性驗收**（對官方 vLLM） | 小豆 | 參考檔 `ref_mistral5_nano_assistant.safetensors` → `strata_quality_bridge.py make-inputs --max-context 34000` → `NC_GOLDEN_TEACHER_K=256` golden（`--ctx 262144`，`--kv q4_0` 與 `fp16`，研究 build 另加 `fq8_0`）→ `to-basalt` → Basalt `score.py`（先 `--smoke`，再全套） | 引擎門檻：全套 assistant KLD ≤ 0.0065 且 Top-1 ≥ 97.2%（Basalt 等級）；≤ 0.003／≥ 98.2% 為 capy-flash 等級。KV 各組以 `--basalt2` 配對比較，差異小於配對誤差棒視為無差別 |
| **E1C** | 16K／32K／64K／128K／256K 設定是否改變運算 | 小豆 | `mac_sweep.sh golden`：同一序列（長歌行實際輸出的 token，<16K）在各 ctx 下 golden；先同組重跑兩次求決定性 | 預測逐位元相同（01 S2）。若同 KV 不同 ctx 有任何差異 → 引擎缺陷，首差位置與 E2 定位 |
| **E1L** | 實際使用長度 512～16384 及更長的數值行為 | 小豆 | 同上 golden，`golden_compare` 依位置分桶（512、1K、2K、4K、8K、16K、32K…），另做 64K／128K／200K 自然長序列（ctx 256K） | 每桶 KLD(fp16→q4_0)、熵、Top-1；特別看 2048 邊界前後 |
| **E2** | 首個偏差層 | 小豆 | `mac_sweep.sh trace`：前 2112 token（跨 2048）逐 block 殘差流；ctx 16K vs 256K、q4_0／fq8_0 vs fp16 | `trace_diff` 給出第一個不同的 call／block／row；KV 組預期第一個差異在第一個注意力 block（block 3） |
| **E3** | KV 量化 vs 上下文設定的分離 | 小豆 | E1C（同 KV 變 ctx）× E1L（同 ctx 變 KV）交叉 | 兩者各自歸因；KV 影響量化為「每長度桶 KLD 增量」 |
| **E4** | DSA 選鍵統計 | 小豆（需研究 build 加 log，R1） | 每步記錄：正分數個數、平手 0 分的名額、最近 64 個位置是否入選 | 若最近位置大量落選且 E1Q 正常 → 屬模型原生行為，不改 |
| **E5** | 萬字長歌行實測 | 小豆（8080 或研究 port）＋Hermes（UL7 路徑） | `run_longgen.py`：`changge_10k` × 設定（card、greedy、t0.7、Hermes 實際）× seed 1～3；一次只跑一個、至少 2 槽空閒才送 | `longgen_eval`：每篇字數、distinct-n、跨篇 8 字重複率、最長共同子字串、重複句、句式範本率、循環起點（第幾篇、第幾字）、對仗與押韻代理指標、篇數與總字數遵從 |
| **E6** | DMTP 驗證邏輯 | 小豆 | `mac_sweep.sh dmtp`：同提示 greedy 1024 token，有／無 drafter | 預期 token 完全相同；不同即引擎缺陷 |
| **E7** | 四槽並行 vs 單請求 | 小豆 | `concurrency_check.py`：S（單獨）、P4（四個不同提示同時）、R4（同提示四份同時），greedy 與固定 seed 取樣；S 重跑一次作決定性基準 | 預期逐字相同；只在 P4／R4 不同 → 並行或 Q8 head cohort 缺陷 |
| **E8** | 獨立參考引擎對照 | 可選，需你同意 | 首選：E1Q 本身（官方 vLLM 參考檔，免搬權重）。次選：同一 MXFP4 GGUF 在 ODA 用 repo 內 CUDA 引擎（支援 GGUF type 39 與 `--kv bf16/q8_0/q4_0`）；需把兩個分片（53 GB）複製到 ODA | 區分 Strata Metal 實作 vs 模型 |
| **E9** | 四類長篇（詩歌、小說、技術報告、程式） | 小豆 | `prompts/` 四個提示 × E5 同設定 | 同 E5 指標；程式用重複行與重複 5 行視窗 |

記憶體估算（每槽，256K，8 個注意力層；indexer FP16 0.5 GiB 不變）：Q4_0 K+V 0.56 GiB、Q8_0 1.06 GiB、K8V4 0.81 GiB、FP16 2.0 GiB。研究行程單槽 256K FP16 只需約 2.5 GiB KV＋scratch，但 trunk 私有副本與 Metal 工作集尚無實測，故由閘門即時判斷。

輸出規範（推到本分支 `evidence/`）：每組的 `*.json` 摘要、`sweep.log`、各行程 stderr 前後 200 行、原始生成文字 `.txt`、請求內容（無金鑰）；大檔（trace、golden `.bin`）不進 git，只留 SHA256 與摘要。
