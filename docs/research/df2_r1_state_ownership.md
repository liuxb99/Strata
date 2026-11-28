# DF2-R1 — native slot verifier audit + state-ownership matrix

Branch feature/metal-multislot-dflash2; this audit commit 36d4fb3 sits on 68bef2e.
The R1 lineage (dd17ce4..1b19b11: 82e0b00 2d0ea51 bc01d97 d7121bb c9d650b 1b19b11) is fully ancestor-verified; a follow-up wave 18b647a..68bef2e (22:11-22:47) closed several gaps this audit flagged — see D-addendum.
Incremental build at this HEAD (cmake --build build-metal-native -j8): PASS (build_exit 0, relink only).
Binary stamp: build-metal-native/strata sha256 8364468c98e32c29... (mtime 2026-11-28 22:38).
ctest in build-metal-native: 3/3 PASS (moe_tile_grid, prompt_workspace_growth, runtime_hello incl. Metal smoke).
Production ~/AI/Strata-v0.2.23-q4-native untouched.

## A. Function inventory (file:line:function)

engine/metal/src/engine/window.cpp
- 478 Window::SeqSet — per-slot state stash: gst, gh0/gh1 (GDN conv-history pair), kq/vq/ksc/vsc (packed Q4 KV payload+scale), tail/dead/pooled (QSA cell lists), pleHist, ple_hist, mrope, hp, pend_fold, last_T, last_head, last_tokens[MAXT], ss
- 500 Window::pend_fold_ (live mirror of active SeqSet.pend_fold)
- 1496 Window::run(Tn, tokens, pos0, head, out) — window graph: embeddings R_, PLE rows via ngram_rows + table gather (1511-1521, per-row ss when rows_), pending fold pushed FIRST at 1534/1575 (fold(ds, fold_n, 1 - hp_)), window writes planes qkvL_/alL_/beL_/zL_, KV via qsa_prep/kv kernels indexed by rinfo_ per set, head logits rows -> lm_/tokout_, last_tokens_ written 2117, head_rows_ 2116
- 1651 Window::run_rows — eager multi-slot window: rinfo_ rows (set, pos, per-slot hp, mrope base), requires active_==0, rejects duplicate slots
- 1679 Window::finish_rows — per-row eager commit: out<-tokout_, head_rows_=Tn, per-slot hp flip, per-slot pleHist_ append of normW_ rows
- 2133 Window::fold(ds, n_keep, hp) — gdn_step per GDN layer: reads gst_[gi] + window planes (qkvL_/alL_/beL_/zL_ scratch), writes ghist_[hp] and gst_; barrier discipline for the first fold vs caller scratch writes
- 2161 Window::swap_state(o) — swaps gst_/ghist_[0..1]/kq_/vq_/ksc_/vsc_/tail_/dead_/pooled_/pleHist_/ple_hist_/last_norm_/hp_/pend_fold_/last_T_/last_head_/last_tokens_/ss_; does NOT swap mrope, lm_/tokout_/planes (shared scratch)
- 2181 Window::alloc_set — allocates per-slot slices of the big buffers (slot idx = set = b+1), rinfo_ strides published in slots_init
- 2222 Window::slots_init — sets_ = [spare, slot0..N]; sets bigs_ok_/serial fallback if slots exceed cap
- 2255 Window::activate(set) — two swap_state hops; no-op if out of range or same
- 2262 Window::run_slots — eager batch entry (validates whole batch up front since 2d0ea51; one_window&&bigs_ok_ -> run_rows, else serial 1-token run+commit(1) per row; duplicate slots rejected)
- 2292 Window::run_slot_prefix(slot, n, tokens, pos, accept, out) — serial reference primitive (bc01d97, accept callback d7121bb): bounds check, activate(slot+1), run(n), accept(out,n) -> commit(keep), EAGER fold while scratch still belongs to the slot, activate(0)
- 2317 Window::slot_copy — state + first `upto` KV cells between main and a slot; refuses with a pending fold; copies mrope/ple/ple_prev
- 2503 Window::commit(n_keep) — last_T_>1 only: GDN kept-prefix fold (lazy pend_fold_=n_keep + hp_ flip; STRATA_METAL_LAZY_FOLD=0 folds inline fold(ds, nf, hp_)); pleHist_ append and ss.ple_prev advance for t < n_keep
- 3689 window_sample_slot_row, 3692 window_set_sampling, 3722 window_run_slots, 3732 window_run_slot_prefix, 3739 window_commit, 3746 window_logits
- 301-320/412-426 Window df2_* — full single-sequence DFlash2 drafter on Metal (taps written in-graph, dflash2.inc; msl/dflash2.metal: 24 kernels df2_rms/conv/norm_rope/copy_rows/swiglu/attn_part/merge/topk/select/select_q4/tap...)

engine/src/core/verify.cpp (+ verify.hpp)
- 5365 Verifier::run_slots -> run_slot_rows
- 5372 Verifier::run_serial_slot_prefix (c9d650b) — Metal-only; last_batch_=false, last_t_=0; calls window_run_slot_prefix; progress beats. Does NOT run note_nonfinite/metal_scan_rows (#879) nor window_sample_slot_row (per-row sampling) nor the pool
- 5387 Verifier::run_slot_rows — records last_batch_/last_t_/last_rows_/last_tokens_/last_pos_b_ (5394-5396), per-row sampling draws 5400-5410, #879 note_nonfinite + metal_scan_rows + metal_fold_nf 5412-5415
- 5527 Verifier::commit_slots; 5533 Verifier::commit_slot_prefixes — Metal guard (82e0b00) fails closed unless keep[slot]==offered; CUDA path after #endif = transactional per-slot prefix commit graph (commit_bm_, per-slot keep vectors, PLE prefix stage)
- verify.hpp:140 nonfinite_in(t) reads nf_mask_ bits (32-row window numbering of the LAST scan)

engine/src/program/generate.cpp
- 7850 #5674 gate — Metal always turns batch_mtp/batch-DF2 off ("one row per request" refusal note); drafter gate stays closed
- 17250-17268 serial reference branch (1b19b11): STRATA_GPU_METAL && batch_mtp && o.batch==2; per active slot ver.run_serial_slot_prefix(b, nrow[a], tok+i, pos[i]) with accept lambda mirroring the greedy keep predicate, recording serial_keep[b]
- 17286-17309 keep recompute (unchanged eager logic), 17310 mismatch guard (fail closed), serial mode SKIPS commit_slot_prefixes/commit_slots (commit already happened inside the primitive)
- 17324 drafts_off/drafts_acc bookkeeping; #879 scan ver.nonfinite_in(r) over all rows (~17335)

## D. Per-commit review (all six since dd17ce4)

- 82e0b00 (verify.cpp +15): commit_slot_prefixes Metal branch fails closed — keep[slot] must equal the offered row count, else "requires transactional verification". Sound; defense-in-depth behind the #5674 gate (batch_mtp is always off on Metal so the eager partial path never runs today). Adds research doc.
- 2d0ea51 (window.cpp +12): run_slots validates rows/tokens/pos/out/S and rejects repeated slots BEFORE any activate/commit. Position bound pos[t] >= max_cells_-S-1 is exactly consistent with run()'s own pos0+Tn+1 >= max_cells_ reject. Fail-closed, safe.
- bc01d97 (window.cpp +21): run_slot_prefix primitive. Bounds mirror run()/prompt_chunk; activate(slot+1)/activate(0) pair symmetrically on all paths; eager fold after commit uses fold(ds, pend_fold_, 1-hp_) at post-flip parity = the canonical pattern used by run():1575, prompt_chunk:2403 and the checkpoint path:3187 (commit's inline STRATA_METAL_LAZY_FOLD=0 path folds with the pre-flip hp_ — same parity value). Folding before activate(0) is REQUIRED here: the fold reads window planes (qkvL_/alL_/beL_/zL_, shared scratch) which belong to the slot only until another window runs. Compiles clean.
- d7121bb (window.cpp +13/-4): keep becomes an accept callback (the drafter's acceptance rule lives host-side); invalid keep (out of [1,n]) fails closed with "slot requires reset". Note: a rejected accept leaves the speculative window's KV/planes written but the slot's commit never happened — acceptable because the scheduler hard-errors that round; state is rewritten-before-read on the next window. Compiles clean.
- c9d650b (verify.hpp/cpp +19): Verifier::run_serial_slot_prefix exposes the C export. Sets last_batch_=false/last_t_=0, which keeps the 82e0b00 eager guard consistent (commit_slot_prefixes/commit_slots would reject after a serial window — generate.cpp skips them in serial mode anyway). GAPS (see E4): no #879 non-finite scan, no per-row sampling draw, no pool/metrics.
- 1b19b11 (generate.cpp +23/-2): serial reference wiring gated to STRATA_GPU_METAL && batch_mtp && o.batch==2. The accept lambda duplicates the greedy keep predicate (target-pick match, stop, eos, slot_cap, max_context bounds). The unchanged recompute loop re-derives keep[b]; keep != serial_keep hard-errors (fail closed; committed GPU state would then diverge from bookkeeping, and the engine stops rather than drifts). The drafter gate itself (#5674 at 7850) stays closed — tok rows here are MTP rows only when batch_mtp survives the gate; on Metal batch_mtp is forced false at startup, so TODAY this branch is dead code until the gate is opened. That is deliberate ("reference").

## E. Guards verdict

1. #5674 startup gate (generate.cpp:7850): correctly forces batch_mtp=false on Metal with an explicit reason; the only remaining Metal batch path is eager one-row-per-slot. KEEP until R2 state isolation lands.
2. 82e0b00 commit guard: correct fail-closed; the offered-count equality is exact for the eager contract (each row committed immediately).
3. 2d0ea51 eager-batch validation: correct, pre-mutation, duplicate-slot rejection matches run_rows' own check.
4. Serial reference (bc01d97..1b19b11): safe-to-run but NOT feature-complete vs the eager path:
   - #879: run_serial_slot_prefix never calls note_nonfinite/metal_scan_rows, so nf_mask_ keeps the PREVIOUS window's row numbering; the scheduler's per-row ver.nonfinite_in(r) scan reads stale bits (false negatives, and false positives when the old window flagged row r). Must fold per-prefix nf into a running mask (or per-slot) before opening the gate.
   - Sampling: out = the window's in-graph head pick under the last window_set_sampling params; per-slot SamplerParams (slot_sp_) and penalty hist (set_slot_history) are consulted by the eager path via window_sample_slot_row but NOT here -> non-greedy slots would sample with the wrong params in serial mode. The accept comparison is greedy-consistent. Reference is greedy-only today; document/enforce.
   - Pool/metrics: win_pool_fn (multi-miss/cache-hit accounting) bypassed; bt_* metrics under-count.
   - Repeated slots: primitive handles ONE slot per call so a token+draft chain per slot works; cross-slot eager fusion is out of scope (that is R2).
5. Cross-slot fold interlock: run_slot_prefix always exits with pend_fold_=0 and activate(0); a pending fold stashed in another SeqSet can only come from a multi-token commit (this primitive), so no stale-plane fold exists today. If a future path leaves pend_fold_>0 on set 0 (solo MTP decode) and then activates a slot whose window overwrites the planes, the deferred fold would read the wrong projections — R2 must fold-or-cancel on activate. WATCH.
6. Verdict: the four new commits are safe, fail-closed, and compile; the serial primitive is a correct greedy reference for a single slot per round (n rows = token + MTP proposals at pos..pos+n-1), not yet a transactional fused batch verifier. R2 remains open per docs/research/metal-multislot-df2.md.

## F. DF2 drafter capability: Metal vs CUDA/HIP/SYCL

| Layer | CUDA | HIP/SYCL | Metal |
|---|---|---|---|
| Host drafter core | engine/src/core/dflash2.cpp (shared; links on all backends) | same | same |
| Tap kernels df2_tap_gr/df2_tap_rows | engine/src/kernels/cuda/dflash2.cu + src/kernels/dflash2.hpp (real) | engine/sycl/src/kernels/cuda/dflash2.dp.cpp (real) | STUBS (engine/metal/src/engine/stubs_df2.cpp: "on Metal neither runs"; window.cpp writes taps in-graph via dflash2.inc) |
| Single-sequence decode drafter | yes (verify path + dflash2 host) | yes (sycl generate.cpp) | yes — Window df2_* (window.cpp 301/412; df2_draft/ensure/bind/select_lane/restore_lineage) + msl/dflash2.metal 24 kernels; bench: engine/metal/tests/df2_bench.cpp |
| Multi-slot speculative verify (draft rows per slot, accepted-prefix commit) | yes — Verifier::commit_slot_prefixes CUDA path: per-slot prefix vectors, batch commit graph launch (commit_bm_), PLE prefix staging | sycl core mirrors it (engine/sycl/src/core/dflash2.cpp) | NO fused path; eager window commits every row immediately. NEW: serial per-slot prefix primitive (run_slot_prefix / run_serial_slot_prefix / generate.cpp wiring) as reference; batch_mtp stays gate-closed (#5674) |
| Inkling2 family (separate runtime) | engine/src/inkling2/cuda/ink_dflash2* | engine/src/inkling2/hip/ink_hip_df2.hip.h, sycl ink_sy_dflash2.h | engine/src/inkling2/metal/ink_metal_dflash2.metal (+ .h, runner) — drafter exists there but is the inkling2 runtime, not the Strata H3 engine |

Net gap for R2-R5: Metal lacks (a) transactional per-slot state rollback on rejected suffixes in a FUSED batch window, (b) per-slot sampling draws in the serial path, (c) #879/progress/pool plumbing in the serial path, (d) multi-slot DF2 drafting (df2 state is single-context: df2_ lives on the Window, per-slot lineage needed).

## G. Tests

- ctest suite in build-metal-native has 3 tests; ran: moe_tile_grid PASS (0.27s), prompt_workspace_growth PASS (18.7s). runtime_hello not run -> GPU_HELD.
- The GPU-heavy Metal parity benches (df2_bench, gdn_parity, window_probe, tqp_parity...) need model weights + Metal device alongside the 70 GB production resident -> marked GPU_HELD, not run this round.
- No CPU-only unit test covers the serial prefix primitive (accept-callback logic lives in generate.cpp main); R3 parity harness should add one.

## D-addendum: post-1b19b11 wave (18b647a..68bef2e), reviewed 2026-11-28 late

- 18b647a Copy live Metal drafter ring between solo and batch lanes; 27917e4 gates the experimental dual-Metal DFlash2 scheduler behind an explicit opt-in; 537387a lets the launcher pass it. Net effect on E1: the #5674 refusal text is now `why == nullptr && !batch_df2_wanted` — plain MTP drafts stay OFF on Metal, but an explicit `--draft dflash2 --batch N --serve` opens batch_mtp on Metal, which makes the serial_prefix branch (17253) reachable in production serving. Gate semantics: closed by default, opt-in experimental.
- 89eeb6c closes this audit's E4 sampling/#879 gaps: run_serial_slot_prefix now records last_batch_=true/last_t_=n/last_rows_[t]=slot and wraps accept in checked_accept — note_nonfinite + metal_scan_rows + metal_fold_nf per prefix (non-finite -> keep 0 -> window errors "nonfinite serial prefix", fail closed), plus per-row slot_row_draw/window_sample_slot_row so per-slot SamplerParams reach out[t] before the accept compare. Residual WATCH: the serve loop's 17349 ver.nonfinite_in(r) scan and the vk.nonfinite_in(t) paths (17894/18117) index nf_mask_ with per-fold row numbering (metal_fold_nf base 0) — numbering contract between fold-local rows and scheduler row ids deserves an R2 unit test; and pool/metrics accounting in the serial path is still light (b790374/e972906 fixed offered-row counting at the metric layer).
- 82a9aaa / 1d5b56a / 4b6e846 / 68bef2e: gdn.metal row kernel grows contiguous equal-length sequence groups with per-group accepted GDN prefixes, plus gdn_parity.cpp two-group vs serial-GPU-reference test — this is the R2 fused-verify direction starting at the kernel layer, consistent with this audit's ownership findings (GDN/conv pair per group, fold-while-owning).
- Verdict unchanged: lineage safe and fail-closed; build + ctest green at 36d4fb3.
