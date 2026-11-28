# DF2-R2 state — WATCH fixes + dual-path advance

Repo branch `feature/metal-multislot-dflash2`, after `c59dd7b` (R1).

## WATCH-1 — nf_mask_ row-numbering contract (fixed, tested)

The serial slot-prefix path folded each slot's own window scan into the round
mask unshifted: two prefixes' fold-local row `t` landed on the same mask bit
and `Verifier::nonfinite_in(r)` read a different row than the serve loop built.

- `engine/include/strata/core/nonfinite_rows.hpp` — `NonfiniteRows` is now the
  single owner of the contract: bit `r` of `mask` is the SCHEDULER row `r` of
  the round (request `a` owns `first[a] .. first[a]+nrow[a]-1`); `fold(scan,
  row_base, count, pos_b, pos0)` clamps the scan to the fold's rows and keeps
  the lowest flagged scheduler row for `row`/`pos`.
- `run_serial_slot_prefix(..., int row_base, ...)` (verify.hpp/cpp) — the serve
  loop (generate.cpp) passes the row's flattened index `i`; solo/eager batch
  windows fold at `row_base = 0` (their rounds' scheduler rows are their own
  window rows).
- `engine/metal/tests/nf_row_contract_test.cpp` — host-only ctest: pins the
  scheduler shift, the prefix collision fix, lowest-row-wins reading,
  position lookup, fold monotonicity, and out-of-range scan clamping.
  **PASS** (registered via the tests foreach in engine/metal/CMakeLists.txt).

## WATCH-2 — activate() fold-or-cancel interlock (implemented; runtime net = PARTIAL)

`pend_fold_` pairs the live set's accepted prefix with the window planes, and
the planes stop belonging to that set when another set runs a window.
`Window::activate` (window.cpp) now folds any pending commit *before* the
`swap_state` pair, so a set switch can no longer strand a pending fold on
overwritten planes or land it on the incoming set's state.  Invariant kept:
only the live set may hold a pending fold; the `swap_state` carry of
`pend_fold_` always sees 0 out.

- Regression net: full ctest **4/4 PASS** twice (`moe_tile_grid`,
  `nf_row_contract_test`, `prompt_workspace_growth`, `runtime_hello`).
- `prompt_workspace_growth` was flaking under memory pressure (its dealloc
  check raced Metal's asynchronous buffer release).  The harness now polls the
  weak refs up to 2 s — same contract, no longer driver-latency dependent.
- No unit test drives `Window::activate` directly (it needs a loaded model);
  the model-level set-switch exercise waits for a free GPU — see gate below.

## Dual-path transactional verifier (PARTIAL)

Reused primitives: `Window::run_slot_prefix` (activate → run → accept → own-slot
`commit(keep)` → fold-inside-slot → activate(0)), the R2 `row_base` fold, and
the activate interlock together give per-path accept/reject/commit isolation at
the engine level: `commit(keep)` folds only rows `[0, keep)` of the path's own
window into the path's own state regions.

- `engine/metal/tests/gdn_parity.cpp` (extends `4b6e846`'s dual-sequence vs
  serial-GPU-reference block): new **transaction section** — both paths
  grouped-advance, path 0 is rejected (state region rolled back), a second
  grouped step runs from the mixed live state, and committed path 1 must come
  out identical to a serial continuation from its own committed state.
  This pins "reject does not touch the other path's state" at kernel level.
  Compiled PASS; **not executed: GPU_HELD** (the 8080 serve + strata-vision
  were live and free-memory was 33 %, under the bench gate).
- `dual_accept_test` is registered in the CMake foreach conditional but the
  test file (real mixed Chinese/code prompts through the dflash2 accept path
  with a loaded model) is the remaining R2 item — it is a model+GPU run and
  must wait for the gate (no strata serve process && free ≥ 60 %).

## Gate note

Formal serve (`~/AI/Strata-v0.2.23-q4-native`, port 8080) held the GPU for the
whole R2 session; per the bench rule, `gdn_parity`/`df2_bench` class runs are
marked `GPU_HELD`, not skipped silently.  To finish: run
`./build-metal-native/gdn_parity` when the serve is down, then the
mixed-prompt accept-path bench.

## Commits

- `056c106` DF2-R2 WATCH-1 (fold at scheduler row numbering + contract test)
- `1c4820e` DF2-R2 WATCH-2 (activate folds pending commit before swap + harness poll)
- (this commit) DF2-R2 dual-path: transaction isolation section in gdn_parity + state doc

Push status: `PUSH_PENDING` — GitHub credentials for `liuxb99` are failing
(non-interactive auth), parent agent handling.
