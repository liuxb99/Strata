# Strata + TELA H3 shared memory — R2 research report (English)

Status: **research and specification; every saving below is derived from source (SOURCE) and is NOT_VERIFIED on hardware.** No production code changed, nothing deployed, Strata 8080 untouched, no GPU work run, no Python/PyTorch/ComfyUI introduced. The 36.22 GiB admission floor is unchanged.

Baselines: Strata R1 `research/strata-tela-shared-gpu@2b40af0`, Strata `main@3531a7c`; mmh3 `h3-speed-project@aee91fa` plus six existing candidate branches; Director `AI-Movies-go rd/director2@2f094356`.

## 1. Findings

1. **R1's 8.7 GiB estimate does not hold.** The 1 GiB pool cap and the bounded text encoder are already mandatory in the Pose guard (`src/metal.rs:279–285`), and the 22-frame recipe passes `--context`, so the text encoder is never loaded. Relative to the Pose baseline, only the tiled skip remains, about 0.75 GiB at full resolution.
2. **The largest item in H3 is the fully resident DiT, about 19.53 GiB.** `load_dit()` → `load_fitting()` loads the whole checkpoint whenever it fits under `--vram-budget 23` (`dit.rs:271, 289`, `streaming.rs:42`).
3. **Full-resolution Pose most likely does not fit 23 GiB on today's baseline.** The engine's own work estimate at 1344×768×124 is 21.41 GiB (`dit.rs:539`); with 19.53 GiB of weights the first forward pass would likely fail to allocate (INFERRED).
4. **Top three options**, ranked by peak reduction:
   - **O1 bounded DiT streaming**, reusing the existing `bounded-dit` / `stream-regions` candidates: weights drop from 19.53 GiB to 1–3 regions (1.08–3.24 GiB), **16.3–18.5 GiB saved**. A full-resolution step takes about 46 s, so re-reading 20.97 GB per pass needs only about 0.46 GB/s to hide behind compute; the 22-frame recipe will get slower.
   - **O2 feed-forward row chunking**, the pattern of diffusers `enable_forward_chunking`, implemented like mmh3's existing tiled skip: the expanded FFN buffer falls from 3.98 GiB to 0.44 GiB at full resolution, **3.55 GiB saved**.
   - **O3 sampling-phase pool**: enlarge the pool only during sampling and charge it to `--vram-budget`, removing the per-block reallocation and page faults of multi-GiB buffers; no peak increase, expected speedup.
5. Combined, the full-resolution sampling peak is estimated at **about 9–11 GiB** (INFERRED), down from "19.53 GiB plus activations", which also makes a mid-run veto much less likely.
6. The Director ledger gains a cross-category consistency check, free-memory slope prediction, block-level yield, a circuit breaker and a shadow model. The provisional Strata warning level of 36.65 GiB only stops admissions and makes H3 yield; **Strata is never signalled**.
7. Strata R21 allocates its KV once at start-up (five sets, 14.78 GiB), so it does not grow with context. The main coexistence risks are Strata latency while H3 saturates the GPU during sampling, and macOS reclaiming Strata's unwired model pages during large allocations; both need on-device measurement.
8. Threshold: `pose_headroom_bytes()` is parameterised by `--vram-budget`. If measured peaks confirm about 10 GiB, a 12 GiB budget gives 25.22 GiB through the same formula. That requires the five pieces of evidence in `05` §3.3 and the user's decision; it is not changed in this round.

## 2. Documents

| File | Content |
|---|---|
| `01-R1審查與缺口.md` | Independent review of R1, 11 gaps, corrected estimates |
| `02-H3記憶體生命週期.md` | Phase order, lifetime chart, release-now / after-GPU / reusable / must-keep matrix, per-phase peak derivation |
| `03-峰值最佳化方案比較.md` | Options O1–O7, ranking, combined estimate, rejected items |
| `04-Director准入與回滾規格.md` | Accounting domains, admission formula, monitoring, yield procedure, rejection codes, circuit breaker, shadow model |
| `05-Strata共存與動態門檻.md` | KV stability, per-phase impact on Strata, floor composition and adoption criteria |
| `06-R2實作任務與驗收.md` | Integration cherry-pick results, tasks T-A–T-I, unit / Metal-fixture / on-device acceptance |

## 3. Decisions for the user

| ID | Decision |
|---|---|
| D-R2-1 | Authorise creating the mmh3 integration branch in `h3-speed-project` (this session only has read access there) |
| D-R2-2 | Agree that O3 changes the Pose guard's "pool fixed at 1 GiB" to "1 GiB outside sampling, charged to `--vram-budget` during sampling" |
| D-R2-3 | Time window for on-device acceptance (T-G) |
| D-R2-4 | R1's D8: allow one small probe request to 8080 every 60 s during acceptance |
| D-R2-5 | Whether to revisit `--vram-budget` (and therefore the floor) later, based on measured peaks |
