# Strata 四路 DFlash2 融合版：實際運行觀測

觀測時間：2026-11-29 13:38 CST (UTC+8)。來源：Mac Studio RDC 唯讀巡檢、8080 `/health`、`/metrics`、`ps`、`vm_stat`、`sysctl vm.swapusage`、本地 Git log。非合成 benchmark。

## 日期與版本追溯

| 項目 | 值 |
|---|---|
| 原始生產取樣 | 2026-11-29 13:38:23 +08:00 |
| 技術棧補充查證 | 2026-11-29 13:41:11 +08:00 |
| 時區 | Asia/Taipei (UTC+08:00) |
| 原始報告 commit | f4a808a8a713be79374ebf86c73547cb1e6310cf |
| 本地引擎源碼 HEAD | 65835c1a6 |
| 文檔版本 | 1.1 |

## 技術棧與架構

| 層級 | 實際部署 |
|---|---|
| 硬體 | Apple Mac Studio Mac17,14；Apple M5 Max；128 GiB unified memory |
| 作業系統 | macOS 27.2.1 (26B131)，ARM64 |
| GPU backend | Apple Metal，原生 Mach-O arm64 Strata binary；engine 0.1.70-metal |
| API gateway | Python 3.12.15 virtualenv，TCP 8080；HTTP health/metrics |
| 主模型 | Qwen3.8 Flash Next GSQ-RCO abliterated IQ3_XXS，兩分片 GGUF |
| 模型載入 | GSQ-RCO pack v339、native GGUF、PLE GGUF、native dense GGUF |
| Draft 模型 | qwen3.8-flash-next-dflash2.q4_0-selq4.pack；draft_vocab.bin |
| 推測解碼 | DFlash2、confidence 0.5、CLI spec 4、fallback none；metrics spec 6 |
| 並發 | batch 4、四個獨立 slot；Metal transactional verification 融合（源碼 commit 所述） |
| KV / Context | Q4_0 KV，262144 tokens 上限；slot cache enabled |
| MoE expert 管理 | mmap experts、expert profile、CLI expert-cache 64；metrics expert_slots 84、experts 24576 |
| Prefill / cache | prefill auto、conversation cache 8192 MiB、4 slots、prefill cap 1024 |
| 其他 | Vision enabled；draft-costs 持久化檔案及 engine key；pool_workers 16 |
| 工作負載 | Hermes 等本地代理經 HTTP gateway 使用；同機 h3.c 並行研究 |
| 運維 | RDC 唯讀巡檢；health、metrics、process、VM/swap、Git log |

```text
Agent clients
    -> Python HTTP gateway :8080
    -> Strata native ARM64 engine
       -> four independent request slots / KV Q4_0
       -> DFlash2 draft proposals
       -> target model verification / accept or rollback
       -> Metal GPU execution + unified memory
       -> token responses
```

DFlash2 先提出候選 token，再由主模型驗證；拒絕部分需維持各 slot 狀態一致性。四路融合旨在共用驗證工作中的 GPU 執行機會，不代表四路共享同一對話 KV。此為設計層描述；本次未逐 kernel trace 驗證。量化、mmap 與上下文重用分別處理權重容量、expert 存取與重複 prefill 成本。持久化 draft-costs 存在不等於已證明速度會隨時間提升。

硬體、OS、Python 版本及 binary 架構於 13:41:11 經 RDC 補充查證。編譯器版本、Metal SDK 版本、模型及 binary SHA256 未採集，不作推定。

## 部署

- 工作樹 `Strata-rdc-fused`，執行檔 `build-rdc/strata`，PID 79064，運行 3h02m。
- 本地 HEAD `65835c1a6`：Metal: fuse transactional DFlash2 verification across up to four slots。未獨立核對執行檔 hash 與 HEAD 的對應。
- 引擎回報 `0.1.70-metal`；模型 `qwen3.8-flash-next-gsq-rco-iq3_xxs`；context 262144，KV q4_0，vision enabled。
- 啟動參數 `--batch 4 --spec 4 --draft dflash2 --draft-conf 0.5 --draft-fallback none`；metrics engine.spec 回報 6，與 CLI 值不同，原因未查證。
- 8080 health OK、loaded=true；Python gateway 監聽 8080。

## 即時實際工作負載

| Slot | 狀態 | Context tokens | tok/s |
|---|---|---:|---:|
| 0 | decoding | 71857 | 36.7 |
| 1 | decoding | 215245 | 28.1 |
| 2 | idle | 67022 retained | — |
| 3 | decoding | 13542 | 24.7 |

API aggregate instantaneous 91.8 tok/s，mean 89.6 tok/s；各 slot 速率合計 89.5 tok/s，取樣窗口可能不同。Prefill mean 284.2 tok/s；running=3、parallel=4、queued=0。證明三路實際並發與長上下文可運行，非四路滿載驗收。

## 最近完成請求

| 指標 | A | B |
|---|---:|---:|
| Prompt tokens | 66736 | 213188 |
| Reused tokens | 66675 | 212425 |
| Output tokens | 287 | 1718 |
| Decode tok/s | 30.5 | 25.0 |
| Draft offered | 210 | 1035 |
| Draft accepted | 130 | 675 |
| Draft acceptance | 61.9% | 65.2% |
| Prompt reuse ratio | 99.91% | 99.64% |
| First engine token seconds | 0.493 | 8.148 |

Prompt reuse ratio = reused / prompt tokens，並非通用 cache hit-rate。兩筆樣本不能證明接受率會隨時間上升。

## 記憶體與共存

- Strata RSS 70,883,584 KiB (~67.6 GiB)，CPU 69%（另一取樣 58%）。
- h3.c 同時運行，RSS 9,117,616 KiB (~8.7 GiB)。
- 系統 swap total 29696 MiB，used 28114.56 MiB (~27.5 GiB)，兩次取樣相同。
- memory_pressure system-wide memory free percentage 46%，非實體 RAM 空閒比例；metrics vram_free_mib=44630 為引擎回報。
- Swap 為系統級累積狀態，不能全歸因 Strata；短時持平不足以排除長期 swap I/O 瓶頸。

## 判定與後續

PASS（觀測範圍）：服務健康、四 slot 配置、三路實際並發、215K 長上下文、DFlash2 接受 token、prompt reuse、與 h3.c 同時運行。

NOT_VERIFIED：四路滿載穩態、舊版同條件 A/B、長期 swap 增量、GPU 利用率、實際 fused kernel 每次 dispatch 證據、binary provenance。

建議維持當前部署，持續記錄 aggregate/per-slot tok/s、draft acceptance、TTFT、queue、swap delta 與錯誤率；有空閒窗口再做四路滿載及舊版 A/B。不得以本次觀測宣稱已完成全部性能驗收。

本次 RDC 巡檢未重啟、未修改引擎、未干擾 Hermes 任務。
