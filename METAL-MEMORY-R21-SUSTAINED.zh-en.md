# R21：原生 Metal 零重複 KV — 兩小時實機驗收 / Native Metal duplicate-KV removal — sustained qualification

**狀態 / Status: PARTIAL overall; 120-sample sustained field observation PASS, functional qualification PASS; clean cold-prefix throughput and H3 coexistence capacity NOT_VERIFIED.** 本報告補充 [初驗](METAL-MEMORY-R21-PRELIMINARY.md)，不是新版本部署或完整上游發布宣告。This is an additive technical evidence report, not a new deployment, release, or assertion of complete qualification.

## 1. 版本與修復 / Source and fix

- Original main: `8db8753d55850a1e36cf61db19faf8f08fa90f30` (0.1.71), retained by tag `backup/main-0.1.71-before-r21-20261221`.
- The official upstream basis is [Niko1221/Strata c6957016](https://github.com/Niko1221/Strata/commit/c6957016d3345de2c4e1c8121cbf5f11dc6e0250), product 0.2.29 / Control 0.1.77. Main was advanced without force, preserving all prior commits; 2,138 upstream commits and 22 research/evidence commits are distinct.
- Engine code published as `587f020af34acc5e9d689fb53adb2d55b62d1c45` is tree-identical to the separately retained, actually built research source. Main evidence commit: `4c897b3c2bdbc567865ea5309c3dd42c3f1ea046`. Built candidate SHA256: `1f049c3504385c1a2683f05a33fd96e08bc85ff91a98d6f66312b523af0ee816`.
- Native INT8 Window continues to own the actual K/V buffers. Five generic session identities retain metadata but reserve zero duplicate K/V in the opt-in ownership mode; the old generic arena mapping had five FP16 reservations. Checked ownership and layout guards reject unsupported generic paths and expired/cross-thread snapshot sources. The auto expert-cache grant fix is independent and also changes the resulting allocation. See `engine/include/strata/core/layer.hpp`, `engine/src/core/{session,layer,conversation_snapshot}.cpp`, `engine/metal/src/engine/window.cpp`, `engine/src/program/generate.cpp`, and cache tests. The 250ms/120s GPU keepalive mechanism is unchanged.
- 既有原生備份路徑、同權重、4×262144 token、原生 INT8、MTP、工具及視覺能力均保留。完整因果分離尚未完成，不將全部實測 footprint 差額歸於 K/V；共享映射、Metal allocation、RSS、physical footprint 與系統可回收頁面不得相加。

## 2. 四組對照與兩小時觀測 / Four-state comparison and natural workloads

128 GiB Apple Silicon, same model and configured context/slots. Units GiB = 2^30 bytes. Cold/warm point values from prior qualification; natural observations below are 120 samples at one-minute cadence (~119 min between endpoints), different real workloads, not matched controlled replay. No model weights, raw requests, internal host details, logs or cache artifacts are published.

| Physical footprint | Original cold / 舊冷啟 | Original hot / 舊熱機 | Candidate cold / 新冷啟 | Candidate warm / 新熱機 |
|---|---:|---:|---:|---:|
| Point observation | 66.2 | 80.1 | 29.4 | 32.9 |
| Natural workload min / median / max | — | 76.397 / 77.598 / 78.910 | — | 31.575 / 32.940 / 34.653 |

| Observation (120 samples each) | Original median or delta | Candidate median or delta |
|---|---:|---:|
| Physical footprint | 77.598 GiB | 32.940 GiB |
| RSS | 20.026 GiB | 51.275 GiB |
| Process wired footprint field | 15.198 GiB | 15.213 GiB |
| System raw free pages | 24.666 GiB | 2.009 GiB |
| System speculative | 0.991 GiB | 0.030 GiB |
| System inactive | 29.960 GiB | 49.369 GiB |
| System file-backed | 19.157 GiB | 45.353 GiB |
| System anonymous | 42.844 GiB | 35.838 GiB |
| System wired | 38.660 GiB | 38.448 GiB |
| System physical compressor occupancy | 1.751 GiB | 5.121 GiB |
| System swap used (constant over respective window) | 21.978 GiB | 1.123 GiB |
| Swapins delta (16 KiB pages) | 24 | 0 |
| Swapouts delta (16 KiB pages) | 0 | 0 |
| Busy slots histogram (0/1/2/3/4) | 12/6/96/6/0 | 19/9/65/18/9 |

**MEASURED:** Candidate remained on the same engine process throughout its observation, and all four slots were busy at nine sample points; no additional swap-ins or swap-outs. Health afterward returned loaded, vision true and 262144-token capacity; live four slots each retain that capacity. The raw-free range was 0.327–11.191 GiB. Normal system pressure was verified at the endpoint and the preceding full qualification resource checks. No stability failure was observed in this window. No claim of arbitrarily long stability or identical natural traffic is made. Median physical footprint reduction is 44.658 GiB (57.55%); swap-use difference spans a prior restart and distinct workload epochs, so it cannot be attributed to duplicate K/V alone.

**NOT_VERIFIED:** 60–64 GiB of genuinely safe capacity for another GPU engine. Raw free is small despite lower process footprint and higher file-backed/inactive pages. These categories overlap and are not immediately available headroom; neither all file-backed pages nor all inactive pages may be counted as reclaimable. Do not interpret the RSS increase as an equivalent measured physical-footprint increase or sum CPU/GPU aliases. No H3 full-model coexistence was attempted under inadequate raw-free admission. 原 H3 資源門檻不降低；不得透過強制清空快取或依賴 Swap 達標。

## 3. Allocation accounting / 配置帳目

- Original five generic session mappings matched 27.2348 GiB of mapped arena capacity, not physical residency. Candidate five sessions each 479,908,096 metadata bytes; zero generic K/V spans and bytes. Native device Metal allocation 44,767,592,448 bytes; owner interval union 37,019,925,676 bytes; separate accounting domains.
- Original generic expert cache grant 10240 slots / 16640 MiB versus 1500 slots / 2437 MiB candidate. Actual independent reduction is not inferred from theoretical capacity. Same-process historical mixed statistics are not a reliable 46.6 GiB physical-footprint baseline.
- A warm 1024-context bounded five-session test found ~100.03 MiB footprint difference, matching the measured small-case allocation delta after GPU warmup. This does not establish full-system savings by extrapolation. Bounded owner/restore/fence tests did not prove full production checkpoint compatibility across incompatible layouts.

## 4. Function, speed, and remaining gates / 功能、速度與門檻

| Evidence | Verdict |
|---|---|
| Native build / window probe; auto cache regression 19/19 | PASS |
| Real solo near-244K prompt needle; four near-240K prompt needles; four concurrent 8017-token prompts ×1536 generated tokens, correct keys; 131 simultaneous-advancing polls | PASS (actual slot access, not four simultaneous full-256K decoding) |
| Tool multiplication 17×23=391 and red/blue vision | PASS for tested cases |
| Original cold-prefix four-slot throughput 176.1136 tok/s, 34.8866s | Baseline; four 8K prompts, not full 256K |
| Candidate cache-hit test 231.7494 tok/s, 26.5114s; 6144 own/global output, 108 simultaneous advancing polls; 8012 cached tokens per lane | PASS warm throughput, not comparable cold-prefix test |
| Candidate fresh-prefix 96.8053 own tok/s, 63.4676s, zero cached tokens; 6144 own / 9872 global output | NOT_VERIFIED fair speed (unrelated concurrent output contaminates comparison) |
| A coordinated quiet-window attempt | BLOCKED before submitting any inference; in-flight work did not drain; upstream resumed without terminating jobs |
| Sustained 120 samples, current engine | PASS observed interval, zero swap-outs/increment, healthy endpoint |
| H3 coexistence; fair cold-prefix speed; long-lived checkpoint/roll-back migration across modes | NOT_VERIFIED / pending |

Do not claim the warm-prefix result as a 31.6% uncached speedup. For the final speed gate, let existing tasks finish naturally, use a bounded pause admitting no new upstream work, then produce the same four ×8017 prompt tokens / ×1536 outputs with new uncached keys, require all 6144 global output tokens belong to the test, verify correct response keys, advancing four lanes, normal system pressure and no swap growth, and resume upstream promptly. Do not repeatedly perturb productive workload.

## 5. Rollback and upstream contribution / 回滾與回饋

Use the original saved executable, profile, configuration and hashes; the backup Git tag alone is not a running-service rollback. Preserve original canonical startup file, use exact candidate identity and drain currently active requests before authorized rollback, verify process/listener and device resources are released, restore original intact config and model/slots, validate health/tool route and system pressure. Never double-load or lower context/model precision to meet memory targets. Current service was not restarted to publish source, and its opt-in temporary registration is distinct from formal persistent startup promotion.

The eventual upstream PR should be based on the actual original upstream commit and include only relevant ownership/cap/guard/tests with de-identified reproducible evidence, keeping unrelated upstream history outside PR scope and preserving MIT/attribution. The public fork integrates research now; do not submit an upstream PR as fully accepted until the outstanding comparable-speed and compatibility evidence is resolved.
