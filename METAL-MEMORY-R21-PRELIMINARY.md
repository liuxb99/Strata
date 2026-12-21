# R21 Metal zero-duplicate KV: preliminary device acceptance

Status: **PARTIAL / development branch only**. The replacement passed startup and functional checks on a 128 GiB Apple Silicon Mac. Fair cold-prefix throughput, complete sustained-work acceptance, and the 60–64 GiB safe physical-memory target are not yet verified. No mainline or release promotion is implied.

## Exact source and scope

- Original source: `c6957016d3345de2c4e1c8121cbf5f11dc6e0250`; candidate engine source: `823e25736610c475f7ef27608dfc0a245e228a97`. This document is an evidence-only follow-up; it does not change the candidate binary.
- Native INT8 Window, four 262144-token slots, same model weights, MTP on its supported existing path, prefill 4096, spec 3. No reduced context or slot count. The native keepalive policy (250 ms / 120 s) is unchanged.
- The source separates generic session metadata from actual K/V ownership (`ArenaOwned`, `PendingExternal`, `NativeBorrowed`), rejects unsupported generic compute/graph/restore paths, protects checked snapshot layouts and owner lifetime, and fixes the independent auto expert-cache budget handling. The native ownership mode and exclusive-replacement admission are explicit opt-in research options.
- Existing bounded Metal tests in `engine/metal/probe/window_probe.cpp`, `engine/metal/tests/{buffer_free_test,runtime_hello}.cpp` and the core cache tests cover real shared buffer lifetime, native borrow validation, incompatible checkpoint layout refusal, tagged disk round-trip and stale callback/thread fencing. These bounded tests are not themselves full-model acceptance.

## Measured replacement and allocation

The initial attempt drained and stopped the old instance, but the original isolated-model raw-free floor refused admission. The original was restored. The exclusive replacement path was then used only after verifying the original process had exited and the listener cleared. It checks the original shape, normal pressure and low swap, raw free >=52 GiB, and a conservative conditional budget >=76 GiB: `raw + min(24 GiB, inactive, max(file_backed - 12 GiB, 0))`. This does not classify every inactive page as available; the existing isolated-model floor remains unchanged. Actual successful post-stop raw free was 73.692 GiB, so this successful start also exceeded the old 64 GiB floor. The conditional budget is a launch admission model, not a measure of available physical memory.

| Check | Original | Candidate |
|---|---:|---:|
| Cold footprint (GiB) | 66.2 | 29.4 |
| Warm observed footprint (GiB) | 80.1 (before prior restart) | 32.9 (after qualification) |
| Native configured slots | 4 x 262144 | 4 x 262144 |
| Generic K/V backing | five FP16 arena reservations | five metadata-only sessions, zero K/V spans and bytes |
| Expert-cache allocation grant | 10240 slots / 16640 MiB | 1500 slots / 2437 MiB |
| Swap used after replacement (GiB) | 1.123 (cold restart) | 1.123 |

Candidate startup measured native Metal device allocation 44,767,592,448 bytes, distinct from physical footprint; native owner range union 37,019,925,676 bytes. Each of five generic sessions reported 479,908,096 metadata bytes and zero K/V spans/bytes. The old five generic arena mappings total 27.2348 GiB; virtual mapping is not physical residency. The footprint difference cannot be attributed solely to zero duplicate K/V: the expert budget also changed. Full matched causal A/B/C arms remain pending.

## Functional and performance evidence

- Existing real production smoke and benchmark completed exit 0: correct tool multiply result (17 x 23 = 391), red/blue vision check, solo 244052-token prompt needle, four 240069-token prompt needles, and four concurrent 8017-token prompt / 1536-token completion lanes. Correct per-lane keys; 131 polls showed all four lanes advancing. The near-ceiling run demonstrates four-slot actual long-context access, not four simultaneous full-256K decode throughput. Safety monitoring sampled 691 times over 706.72 s: normal pressure, zero swap-use growth and zero swap-outs increment.
- Historical original reference: 176.1136 total tokens/s for four 8017-token prompts (zero prefix cache) and 1536 output tokens per lane, 34.8866 s. This is not four full-256K decodes.
- Candidate repeat with warmed prefix: 231.7494 total tokens/s, 26.5114 s, 6144 own and 6144 global output tokens, 108 polls with four simultaneously advancing; each prefix had 8012 of 8017 cached tokens. This is not a fair cold-prefix speed comparison.
- Candidate fresh-prefix run: zero cached tokens, 96.8053 own tokens/s, 63.4676 s, 6144 own versus 9872 global output tokens; concurrent unrelated traffic contaminated the result. Neither a clean regression nor a verified speed pass. Do not automatically repeat or interrupt other requests; reserve a controlled quiet interval and rerun the same token lengths with a new uncached synthetic key.
- Interim natural-traffic sample: 87/120 minute samples, same candidate process, footprint 31.575 / 32.960 / 34.653 GiB (min/median/max), raw-free 0.327 / 1.848 / 11.191 GiB, swap-use unchanged at 1.123 GiB and zero swap-out increment. Busy-slot counts: 0:14, 1:6, 2:44, 3:14, 4:9. The low raw-free values and reclaimable pages must be interpreted together; no 60–64 GiB safe capacity or H3 coexistence claim. Natural observation continues; full 120-minute result is pending.

## Rollback plan (host-local, no private configuration in this repository)

1. Retain exact original executable, original launcher configuration and model profile, record integrity hashes locally, preserve the original canonical startup file and the independent candidate profile. Do not copy existing user sessions or credentials into Git.
2. Before any transition, identify both controller and engine, drain all slots and queued/admitting requests where possible, verify the actual service registration is the expected one, and stop only that known candidate instance if rollback is required. Wait for controller/engine exit and listener release; if the identity differs or the listener remains, fail closed rather than double-load.
3. Verify the preserved original binaries and configuration hashes; bootstrap the original via its existing launcher. Confirm loaded model, four 256K slots, tool/vision route, normal pressure and no abnormal swap growth. Preserve candidate evidence separately. Unexpected crash, functional error, slot contamination or a verified major throughput regression requires rollback.
4. This replacement uses a temporary candidate registration; the canonical original startup file remains unchanged. Persistent promotion and actual startup/rollback behavior for that new configuration require explicit acceptance and must not cause an extra restart merely to publish source. Retain both profiles and verify identity before making that transition.

Only de-identified aggregate engineering measurements and source/test references are included. No model weights, binaries, raw request/response contents, private telemetry, host paths, or cache artifacts are published. Remaining gates: clean cold-prefix speed, final sustained measurements and actual safe physical headroom, then formal acceptance and a separately reviewed mainline merge.
