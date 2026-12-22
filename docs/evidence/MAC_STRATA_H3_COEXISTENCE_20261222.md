# Mac 128 GiB Strata + H3 coexistence — read-only evidence, 2026-12-22

Status: **BLOCKED_SAFETY / NOT_VERIFIED**. This is an evidence checkpoint, **not** authorization to run H3, reduce the hard gate, or restart Strata.

## Direct measurements
- Strata PID 53686, `vmmap -summary`: **physical footprint 35.7 GiB**, lifetime peak **39.4 GiB**; graphics IOAccelerator resident 25.9 GiB; mapped-file resident 21.1 GiB; process RSS about 54 GiB. The mapped-file resident, graphics, RSS and physical footprint are different accounting views and **must not be added**.
- Mac has 128 GiB RAM. `meminfo --summary` observed cached files roughly 45–62 GiB, free roughly 3.8–5.7 GiB; these fluctuate with live activity. Cached files/inactive pages are **not guaranteed strict-free capacity**.
- `vm.swapusage` used 1150.06 MiB in consecutive samples; cumulative `vm_stat` swapouts stayed 132563079 in sampled interval. This only proves no observed growth in that interval, not a full-workload safety bound.
- `curl http://127.0.0.1:8080/` returned HTTP 200; no service stopped, no GPU work or model load initiated.

## Existing native guard, not to weaken
- `src/metal.rs`: `pose_headroom_bytes(23, 4_531_220_608)` = 23 GiB H3 budget + 4,531,220,608 checkpoint bytes + 1 GiB pool + 8 GiB guard = about **36.22 GiB strict free**. This is a conservative admission floor, **not a measured peak**.
- `src/metal_pose_admission.rs`: dynamic veto uses strict free, swap used/out, compressor, physical footprint and Metal diagnostics. It is opt-in research-only and **not proof** of end-to-end production coverage.
- `pose_resource_guard` still requires existing external governor/lease and Strata monitoring. Never use `GATE_BYPASSED`, forced cache purge, artificial cache credit, or changed expectations to claim PASS.

## Durable acceptance contract
1. Keep existing Strata 8080, four slots and existing context unchanged; preserve health/latency and never kill/restart it for H3.
2. In existing Director/mmh3 native paths, establish a **per-phase upper bound** for host staging, Metal non-pool allocations, in-flight command buffers, ControlNet, TE, DiT and VAE; only credit deallocation after GPU fence plus independently observed release.
3. Before any non-interruptible stage, require measured strict-free >= worst-case additional demand + external concurrent growth + guard; reject unknown/stale metrics. File cache, inactive, RSS and Metal recommendation are not free credit.
4. Preserve the current 36.22 GiB hard admission floor until a separate reviewed change has actual phase peak, interruption/rollback and adversarial load evidence. No production switch on this research branch.
5. After gated authorization, run **512x288 / 24 fps / 22 frames** R77 Pose through existing native Director lease; require playable MP4, actual Pose injection, Strata health and stable swapout, then test restart persistence. Input MP4 is not generated output.

Next action: inspect existing native phase ledger and ownership/fence paths, then implement minimal bounded-lifetime fixes with regression tests in an isolated branch. **No H3 GPU generation performed here.**

## Strata repository integration note
This document is cross-project read-only evidence mirrored from `liuxb99/h3-speed-project` commit `9f36d39`. It does **not** modify or redeploy the live Strata engine, its four slots, or port 8080. Any future Strata-specific optimization requires independent source changes, regression evidence and an explicit safe rollout. The H3 safety gate remains in mmh3/Director, not in Strata.

## Isolated native build verification (2026-12-22)
- Sparse checkout initially omitted `engine/src/hy4flash_gguf`; added it to the local sparse view (no source change).
- Existing isolated build tree configured with `STRATA_BUILD_HY4_FLASH_METAL=ON`; `cmake --build ... --target strata_hy4_flash_metal_host -j 1` **PASS** (exit 0), and `--target strata_hy4_flash_metal -j 1` **PASS** (exit 0). No model execution.
- Native C++ syntax check for `experts.cpp` PASS; `arena_budget_test.cpp` ran with zero `FAIL` lines, including coexistence negative controls.
- Live Strata HTTP `127.0.0.1:8080/` continued returning 200; swap used 1150.06 MiB in observed samples. No restart or H3 inference.
- `STRATA_H3_COEXISTENCE=1` is **off by default** and not applied to the live engine. This is an initial planning check only: live process memory can grow after arena allocation, and full-service 4-slot / R77 H3 evidence remains absent. Coexistence is **NOT_VERIFIED**.

## HY4 arena-fill runtime guard (2026-12-22)
- `STRATA_H3_COEXISTENCE=1` now checks actual process physical footprint **before every expert arena fill step**, plus next-step bytes and 0.5 GB reserve, against 50% of physical RAM. Unknown/invalid footprint or step fails closed. Already resident arena pages are not added twice.
- Explicit `STRATA_METAL_ARENA_GB` no longer bypasses dynamic arena shrink/grow checks when coexistence is enabled. Without coexistence, prior behavior remains unchanged.
- Four additional positive/negative unit checks PASS; isolated HY4 Metal executable native rebuild PASS; active Strata 8080 HTTP 200 and swap used 1150.06 MiB at verification.
- Scope limitation: this is an **arena-fill guard**, not a continuous post-start runtime footprint governor, and does not establish H3 memory availability or 4-slot workload coexistence. Research branch only; not deployed to live Strata.

## Actual live Qwen4exp engine integration (2026-12-22)
- Live PID 53686 uses `R21-single-replacement/candidate/strata-native` (source `823e2573`), not HY4. The research source HEAD descends from that commit.
- Added default-OFF `STRATA_H3_COEXISTENCE=1` planning and per-arena-fill footprint veto to `engine/metal/src/engine/window.cpp`, the Qwen4exp engine path. Manual arena cannot bypass 50% planning envelope; no live service environment changes.
- Isolated native `strata` target built successfully, `--families` reports `qwen4exp`, and 66 arena-budget tests passed with 0 FAIL. Existing build produced compiler warnings outside the changed logic.
- The rebuilt binary has NOT been promoted to the controller-managed live candidate, no 4-slot load test or post-start footprint governor has been validated, and the H3 safety gate remains BLOCKED. Keep rollback candidate and controller lifecycle unchanged until a controlled cutover.

## Live resident-mode discovery and fail-closed veto (2026-12-22)
- The actually deployed Qwen4exp uses `mode=resident` with mapped model view ~19.9 GB and does **not** call `Window::stream_arena`; the previously deployed opt-in arena guards cannot protect this production path. The environment flag was not enabled in production.
- Four concurrent short live chat requests completed HTTP 200 with correct SLOT1–SLOT4 outputs in 0.45–0.72 s; swap remained 1150.06 MiB. This is a smoke test, not a 256K-context endurance or H3 coexistence test.
- Added a **research-only** `BLOCKED_SAFETY` startup veto when `STRATA_H3_COEXISTENCE=1` is requested with resident experts, preventing a false admission. Native Qwen4exp rebuild PASS; 66 arena-budget unit tests PASS. This veto is NOT deployed to the running service; production remains healthy with opt-in disabled.
- Next implementation requirement: resident model + Metal cache + KV/prompt growth admission under a measured cap, plus runtime checks. Do not enable the opt-in on resident production before this is implemented and qualified.

## Resident footprint/RSS diagnostic primitive (2026-12-22)
- Added a pure arithmetic **diagnostic**, `coexistence_resident_headroom`, using `max(TASK_VM_INFO.phys_footprint, resident_size)` rather than summing overlapping resident RSS and anonymous footprint. It subtracts the proposed next allocation from the 50%-of-physical-memory coexistence envelope and fails closed for unknown/nonfinite measurements.
- Five resident-mode negative/positive checks added; total `arena_budget_test` 71 PASS / 0 FAIL. Isolated native Qwen4exp target rebuild PASS; production 8080 remains HTTP 200.
- This helper is not yet wired to resident allocation call sites. No claim of H3 admission, model live memory reclamation, continuous footprint enforcement, or MP4 output. The production service is deliberately left unchanged and coexistence opt-in disabled.

## Resident post-initialization observable metrics (2026-12-22)
- Added `STRATA_H3_RESIDENT_DIAG=1`, an **independent, default-OFF, observation-only** diagnostic after the Metal resident window has initialized. It logs TASK_VM_INFO physical footprint, RSS and the conservative 50%-envelope headroom using `coexistence_resident_headroom`; an unavailable or over-budget measurement is explicitly marked `BLOCKED_SAFETY`. A positive diagnostic is `OBSERVED`, never `PASS` or H3 permission.
- No allocations, streaming-mode selection, context size, controller flags or live service configuration are changed by this diagnostic.
- Isolated Qwen4exp native build PASS, arena arithmetic 71 PASS / 0 FAIL; no model-load run with the diagnostic enabled yet. Live 8080 remains HTTP 200. H3 remains BLOCKED_SAFETY.
