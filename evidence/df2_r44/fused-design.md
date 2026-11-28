# R44 fused verifier — verified ground truth + implementation spec (PARTIAL close-out)

Status: **PARTIAL**. Kernel-side single-dispatch ragged parity is green on HEAD; the
engine-side fusion (the 紅線 3 item: replace per-slot serial verifier windows with ONE
dispatch covering both slots' ragged chains) is specced here against real code anchors
but was not implemented/tested inside this round's window. A/B re-measure and DF2-vs-no-draft
text consistency therefore remain open (carried to R45).

## What is verified (this round's evidence, on c848f5b / kernels unchanged from 8c9ed13)

- GPU parity on HEAD, run 2026-11-29 with lease `df2-r44` (granted 95 min, released after):
  `gdn_parity`, `gdn_prompt_parity`, `qsa_parity`, `qsa_q4_parity`, `qsa_prompt_parity`
  → all EXIT=0, **44 PASS / 0 FAIL** (`gpu-parity-head.log`).
  This includes 2-slot/2-group single-dispatch ragged cases: `d.grid[1]=2` = two groups
  (two slots) in ONE dispatch, per-token match + keep-prefix commit
  (`gdn_parity.cpp` lines ~113/136: group table at `rinfo[8+4y]`, dispatch with grid.y=groups).
- Host ctest on HEAD: `100% tests passed out of 4` (`ctest-r44.log`) — regression green.
- Kernel facts (read directly, not narrated):
  - `gdn.metal:79` — ragged mode is a RUNTIME switch inside the existing `gdn_step#rows`
    entry: `ragged = gdn_rows && (a.commit == 0x300u || a.commit == 0x400u)`;
    `gdn.metal:103` — commit gate `commit_at = rinfo[8+4y+2]>>8` for 0x400 (keep),
    group meta `rinfo[8+4y+0..3]` = set / chain-start / (parity | keep<<8) / ntok, grid.y=groups.
  - `qsa.metal:144-149` — chain kernels gate on `a.chain_rows && (a.commit&0x300)`;
    `qsa_prep#chain_rows` / `#chain_rows#mrope` entries shipped (line 393/440);
    chain start from group meta word1.
  - `ple.metal:43` `ple_conv_add#chain_rows#mrope` and `mrope.metal:17` chain variant
    read chain start from group table word1 — all per-family kernels have multi-group chain support.
  - Engine never dispatches 0x300/0x400 yet (grep: no `0x300`/`chain_rows`/`b(28` in
    `window.cpp` layer builders) — kernels are ahead of the engine; fusion is host plumbing.
- Engine anchors (real reads this round):
  - `Window::layer()` `window.cpp:1168-1267+`: rows_ mode = `gdn_step#rows`
    (`Constants().i(2,1).b(31,true)`, grid[1]=rows_n_, per-row state/parity/conv via rinfo_
    row table written by `slots_init` header words h[0..7]=strides at `window.cpp:2258-2260`);
    qsa rows_ variants `#rows(#mrope)` at 1244-1263 with `mtl::Arg::B(rinfo_)` tail arg.
  - Group table and per-row table share the SAME rinfo_ buffer region (8+4t words):
    non-ragged rows read entry t as the row; ragged mode reads entry y as the group meta
    and derives chain rows from word1/word3. No new buffer needed.
  - `run()` (`window.cpp:1505-1560`): eager fill loop writes ri[4t] rows
    (packed word0=set|c0<<8, pos, hp, mrope off) with chain-group guard `rows_group_`
    already present (1531, 1536); QSA tail snapshot `capture()` on head windows (1511).
  - `run_slots` (`window.cpp:2288+`): multi-slot validation, "repeated slot requires
    transactional verification" — per-slot chains need separate groups (fusion gives that free).
  - fold/commit: `Window::fold()` 2146+ (`gdn_step#n_keep` fold pass), `Window::commit()`
    2529+; KV fold of committed prefix stages via `fill_chain_row_plane`-style staging
    (1172-1229 read this round, multi-row multi-set: fold dispatch grid[1]=rows_n_);
    `pend_fold_` interlock is single-set today (`activate()` 2276-2282 folds-or-cancels).
  - Correction: earlier compaction narrated `a.commit = head && !rows_ ? 2u : 3u` at
    2240-2302 — does not exist on disk (grep: no `a.commit` in window.cpp). Real commit
    values in layer(): `cm = self_commit?1u:0u` (1177) and rows-mode `1u` (1192).
    Chain-verify "cm==2 taps-only" path is the plain (non-rows) whole-window kernel mode,
    selected nowhere via 2u today. Design must not depend on the narrated snippet.

## Fusion design (R45 implementation map)

Mode: new opt-in `rows_group_` window mode (engine env `STRATA_METAL_DUAL_DF2_FUSED=1`,
default OFF, serial path untouched). Verify pass = ONE run_graph dispatch list over Σn
rows with each slot-chain = one ragged GROUP (grid.y = S groups):

1. fill (mirror eager fill at 1517-1560): token plane = chains concatenated; group meta
   words at ri[8+4y] = (set, chain_start_row_or_cell, parity_slot_b, ntok_b) — exact
   word1 encoding = copy from `gdn_parity.cpp` ri fill (proven against kernel);
   Σn logits rows; tail_tx rows Σn; PLE prev chained per GROUP (extend the rows_group_
   guard at 1531: reset prev at group start, advance within group).
2. dispatch variants per family (all entries already shipped in kernels):
   - gdn: same `#rows` entry, runtime `GdnArgs.commit = 0x300` (verify) — grid[1]=groups.
   - qsa: `qsa_prep#chain_rows(#mrope)` + `qsa_attn#chain_rows(#mrope)` variants;
     qsa_c()/kv_c() add `b(28,true)` + fc29 commit value 0x300/0x400 (kernel reads
     fc29 constant for qsa, runtime struct field for gdn — pass BOTH consistently).
   - ple: `ple_conv_add#rows` → `#chain_rows#mrope` group variant; mrope: chain variant;
     mtp taps: per-row taps staging already Σn (tap_dev plane), slice per group at
     row0_b — host copy loop in verify.cpp accept path uses keep_b slices.
   - wcache key must include groups layout (n0,n1,heads) — extend key construction.
3. accept: host loop per group over the Σn logit rows (reuse `slot_row_draw` +
   `checked_accept`, row_base = first[b]); per-group keeps recorded.
4. commit = ONE second dispatch with same graph group mode, commit 0x400,
   word2 = parity|(keep_b<<8) per group (kernel folds keep prefix into each slot's state,
   flips its parity); KV committed-prefix fold via existing multi-row staging dispatch
   (grid[1]=rows_n_); QSA tail: accepted tx rows apply, rejected rows restore from the
   per-layer `capture()` snapshot (plane-level restore is group-agnostic).
   Engine-side `hp_` flips per slot (SeqSet.hp is already per-slot), pend_fold_ becomes
   per-slot `pend_fold_[set]` (relax the single-set interlock at 2270-2282: fold-or-cancel
   must key on the row's set, or fold inline within the same dispatch batch).
5. PLE history: per-group host commit mirror of `finish_rows()` semantics (append norm
   rows of keep prefix into that slot's pleHist; plePrev/pleBig per group already sized
   rows_*_ × kSlotCap).

Injection sites: `window.hpp` (mode flag + pend_fold_ per-set), `window.cpp` (fill branch,
layer() rows_group_ cases for gdn/qsa/ple/mrope grid+variant+commit, fold interlock,
run_slot_prefix_groups() new host entry ~80 lines), `verify.cpp` (accept/commit orchestration
+ taps slices, ~80 lines), `generate.cpp` dual loop opt-in branch (~30 lines),
`kernels` unchanged (zero MSL edits needed — all variants exist).

Acceptance mapping (mission 驗收三條件):
- (a) single-dispatch evidence: instrument ds.size()/run_graph launches per verify step,
  log `STRATA_VERIFY_PROFILE` line `fused_groups=S disp=1` vs serial `disp=S×(window+fold)`;
  N→1 diff provable from existing per-round profile counters.
- (b) fused-vs-serial per-token parity: NEW host test `df2_dual_fused_test` driving
  Window directly with 2 slots, ragged combos ≥3 incl ntok=1 boundary — serial path
  (run_slot_prefix ×2) vs fused (run_slot_prefix_groups) token-for-token + state/parity
  compare after commit. (Kernel-level 2-group single dispatch already green in gdn_parity;
  host-level remains.)
- (c) warm-norm A/B (1 warm + 2 scored, same prompt/ctx/len): plain baseline 80.03 vs
  serial DF2 87.12 vs fused DF2 effective t/s; fused must ≥ serial to default ON.

## Round debt carried to R45

- DF2 vs no-draft output text consistency (R43 欠帳): recipe ready — reuse fixed
  `evidence/df2_r43/ab_phase.sh` gates + warm-norm rule; blocked this round by rgov swap
  gate (plain-path pure reruns DENIED×3 at R43; swap still elevated) and round overrun.
- Warm-norm A/B fused numbers (needs fused path landed).
- GPU lease released at ~07:16+ this round; R45 re-acquires before serve/bench.
