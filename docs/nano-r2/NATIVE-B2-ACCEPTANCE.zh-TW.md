# Native Nano Metal B2 independent hardware acceptance, 2026-12-24
- Source 57685d79da4ebec53c03a313011cf5a34c285828. ARM64 binary SHA256 3b377d8ac891107b174f1ab30c1f3898aa362f92c0b6e9e05d64e5767b68485d. Official unchanged metallib SHA256 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba.
- Apple M5 Max 128 GiB; identical existing IQ3_XXS model; NC_REPACK=0; no model download/requantization. Each probe generated eight greedy tokens per isolated slot, short prompts only. Actual GPU command-buffer timestamps, not HTTP queuing. One model load, independently allocated mutable contexts. No device row batch claim.
- Explicitly authorized temporary interruption of Nano 8080 (16:13:41 Taipei); verified prior R2 label and immutable binary; three independent test windows restored exact R2 and actual slot/model/UI before exit.

| slots/configured ctx | GPU overlapping pairs / valid pairs | actual Metal device allocated bytes | observed min Free GiB |
|---|---:|---:|---:|
|2 x 32K|6/7|55141351424|see native raw samples|
|4 x 32K|31/42|66988752896|8.054|
|4 x 64K|25/42|68465147904|9.609|
|4 x 128K|35/42|71417937920|0.510|
|4 x 256K|35/42|77323517952|0.069|

All process exits zero; system pressure level 1 and unchanged Swapouts 135266986. Four-slot token outputs exact across all configurations (32 tokens), first two slot outputs exact across two/four. No independent single-slot comparison yet. For 256K actual plan upper 86138585088 bytes = 80.22 GiB including 8 GiB reserve, configured cap 85 GiB; recommended native device working set 107.5 GiB. Free briefly 0.069 GiB, so added DMTP5/vision/full-context load not guaranteed.

**PASS** plain greedy short decode native real four queues and configured 256K, with actual GPU timestamp overlap and cross-configuration output identity.
**NOT_VERIFIED** 4x near-full 256K recall, sustained multi-slot HTTP, true row-batched kernels, multi-slot DMTP5, simultaneous vision/text, stochastic parity/cancel, long uptime; deployment remains prior R2 one slot until complete candidate verifies.
