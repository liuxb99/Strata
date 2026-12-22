# Mac Studio memory investigation and R3 G3/G4 plan (English report)

Date: 2026-12-22. Branch: `liuxb99/Strata` `research/mac-memory-r3-g3g4` (from R2 `40f0f34`). Docs and read-only tools only. No product code changed, nothing deployed, Strata 8080 untouched, no process terminated, no GPU system limit changed, the 36.22 GiB gate unchanged.

## 1. Limitation first

**The Mac Studio could not be reached this round.** Remote Control lists only debian, O87, ODA and UL7, and this session has no remote-devices or computer-use tools. Therefore:

- Every on-device measurement (memory distribution, Metal limits, current `iogpu.wired_limit_mb`, process inventory) is **NOT_VERIFIED**.
- Read-only tools that run directly on the Mac (`tools/`) are delivered, with interpretation rules, acceptance criteria and rollback.
- Source review and the spec are complete.

## 2. Key findings

| # | Finding | Verdict | Basis |
|---|---|---|---|
| 1 | 36.22 GiB = `--vram-budget 23` + ControlNet checkpoint 4.22 + pool 1 + guard 8. It is whole-machine strict free before start, not Metal allocatable capacity | PASS (SOURCE) | `mmh3 src/metal.rs:357` |
| 2 | Metal `recommendedMaxWorkingSetSize` is a per-process advisory cap (about 96 GiB on 128 GB, NOT_VERIFIED), unrelated to current physical free; H3 is bound by strict free | SOURCE + DOC | 02 |
| 3 | Large file cache is not usable: gates count strict free only; macOS keeps free pages low by design; much of the file cache is likely Strata's model pages, wrapped with `bytesNoCopy` and kept wired by its keep-alive. Reclaiming them hurts Strata | INFERRED, NOT_VERIFIED | 02 §3; Strata `mtl_rt.mm` |
| 4 | `iogpu.wired_limit_mb` only raises the wire cap and creates no free pages; it is not the current bottleneck; do not change it | DOC + inference | 02 §2 |
| 5 | **O1/O2 lower H3's in-process peak but do not make the 36.22 gate easier to pass.** The only way to raise strict free without touching Strata is to cleanly exit truly idle processes (G3) | SOURCE | 02 §4, 03 |
| 6 | New defect: mmh3's hard gate counts speculative (file read-ahead) pages as free, unlike the dynamic veto and Director, so it is more optimistic | **FAIL** | `runtime.swift:535` vs `:859` |
| 7 | O2 chunks the fused INT8 main DiT only with `MMH3_METAL_PACKED_FFN_CHUNK=1`; if the formal recipe is INT8, R2's 3.55 GiB is not obtained by default | **FAIL** (vs expectation) | `dit.rs:1409` |
| 8 | G2 reconciles only the failed batch; credits of other in-flight batches remain | PARTIAL | `runtime.swift:198–206` |
| 9 | Director uses a fixed 10-minute timeout with SIGKILL; slower bounded DiT may make full-res Pose time out and leave the fence held | Risk, NOT_VERIFIED | `native_video_lease.go:252` |

Gap: strict free is 15.49 GiB, **20.73 GiB** short of 36.22. Two resident Metal processes already named in source are the legacy H3 server on port 7836 and the Draw Things gRPC worker on 7859; whether they run and how much they hold is NOT_VERIFIED.

## 3. Deliverables

`01`–`05` (ledger and inventory, macOS hidden limits and Metal, safe idle exit, source review, G3/G4 spec) and `tools/` (`mac_mem_ledger.sh`, `metal_probe.swift`, `proc_ledger.swift`, `proc_inventory.sh`). Shell scripts pass `bash -n`; ledger awk and classifier were tested on synthetic data on Linux. The Swift files could not be compiled here: **compile NOT_VERIFIED**.

## 4. R3 G3/G4 order

1. G3-1 on-device ledger and inventory (read-only)
2. G4-1 unify strict-free definition (stricter only)
3. G3-2 clean exit of approved idle processes, measured one by one
4. G4-2 O1 bounded DiT run acceptance (peak −16.3 to −18.5 GiB, SOURCE)
5. G4-3 O2 packed main-DiT chunking with fewer queue drains (−3.5 GiB more, SOURCE)
6. G4-4 tile-aware `work_bytes`
7. G4-5 O3 ledger completion (no pool expansion)
8. G4-6 Director timeout via SIGTERM plus receipt
9. G4-7 peak evidence pack for the user's `--vram-budget` decision

## 5. User decisions

D-R3-1 Mac access or run `tools/` yourself; D-R3-2 confirm protected list; D-R3-3 approve each idle exit (especially 7836, 7859); D-R3-4 allow `sudo powermetrics` (read-only); D-R3-5 run window for G4-2/G4-3; D-R3-6 confirm the formal Pose `--linear-precision`; D-R3-7 whether to revisit `--vram-budget` later (equivalent to changing the gate value; not done here).
