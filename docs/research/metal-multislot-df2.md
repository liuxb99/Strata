# Metal multi-slot DFlash2
Baseline dd17ce4. Production remains isolated.
R1: audit native slot verifier and per-slot drafter ownership. Existing Metal run_slots commits one row immediately; speculative prefix commit requires transactional state, not just removal of #5674 guard.
R2: implement isolated per-slot multi-row verification and accepted-prefix commit; rejected suffix must not mutate recurrence, convolution, PLE or packed KV state.
R3: deterministic parity for 1/2/4 slots, accept/reject/mixed prefixes, cancellation and slot reuse.
R4: share immutable DFlash2 weights, isolate mutable per-slot state, integrate host admission and metrics only after verifier passes.
R5: compare no-draft, MTP and DF2 throughput, TTFT, memory and exact token parity; 256K and four-slot production gate. No production switch before evidence.
