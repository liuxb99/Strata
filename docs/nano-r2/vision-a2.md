# A2 Metal Pixtral full-forward + image injection candidate (host verified)

Parent e60dce27d64dfc0910f6ed1c18098ad914f857ad (A1). Native Metal/MPS
forward now connects all 30 blocks, patch embedding, RMSNorm, Q/K/V, official
2D RoPE, bidirectional per-head attention, residual/output projection, SwiGLU,
channel-major spatial merger, GELU and two projector layers. F32 MPS native
matrix multiplications; only a bounded 128-output-channel BF16 weight tile
is widened; attention uses 128-query score tiles and stable shared-memory host
softmax. No new kernels or full-weight FP32 expansion. Native CUDA GGUF
reference rounds BF16 activations and outputs at each GEMM on SM80+; this
candidate uses FP32 activations/accumulation and final BF16 projection. These
are intentionally not claimed equivalent before independent GPU parity.

Vision is explicitly opt-in, not a production deployment or default. Candidate:
```sh
strata-nemochonk-metal --model "$GGUF" --mmproj "$MMPROJ" \
  --vision-budget-mib 512 --ctx 32768 --no-spec --serve
# stdout INFO ... images=1; READY ...
# stdin: GEN 20 image=/absolute/path.png 1,3,10,...,4
```
The existing server already sends image paths in prompt order and reads INFO
images=1. Exactly one id10 per image required. Percent path escapes %20/%25,
learned img_break embedding between patch rows, text IMG_END (id13) last.
Image embeddings copied to the same [T,3,3072] wide residual layout as
nc_embed, general synchronized forward (no text embedding lookup on image
positions). Image requests never reuse text prefix/drafter cache; no spec for
images, cache reset after image completion. Plain text still follows prior
spec path. Image budget, context preflight and matching queue required.

Local budget estimates (not measured Metal peaks):
64x64 78.546MiB, 128x128 93.779MiB, 224x224 130.930MiB, 448x448
313.566MiB, 600x300 300.086MiB; 960x544 735.44MiB, 1344x768
1347.87MiB, 1540x1540 2946.64MiB. 512MiB only for first five. Formula
in nc_pixtral_forward.hpp; no mmproj mmap, pread may populate file-backed
cache out of budget. Explicit budget does not account for MPS implementation
internal workspace or device/OS/other-process allocations; live device
working-set check is additionally made before encoding, not a general
system safety guarantee. Supervisor must separately enforce actual system
pressure and resident-service protection. No deployment or GPU start here.

Actual host build (single-job, existing official metallib preserved):
```sh
export OUT_DIR=/isolated/candidate-trace/bin OBJ_DIR=/isolated/candidate/obj
export NC_PREBUILT_METALLIB=/authorized/official/nc_kernels.metallib
export NC_PREBUILT_METALLIB_SHA256=3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba
bash engine/src/nemochonk/pack/metal/build_mac.sh
```
Native ARM64 host-linked binary SHA256
0190f67c8f78115ae5e26182ac668c3d036211db085f655647ee246ed27c8a64,
--version "strata-nemochonk 0.1.93 (metal)", build and version exit 0.
Source nc_kernels.metal unchanged. Ordinary actual 64x64 PNG + true 277
tensor header + shape/normalization/RoPE/bounded projection and budget
tests exit 0; A1 sparse header negative controls 7/7. Model payload not read
or device initialized in tests. Trace projects nonzero and finite BF16,
logs `[metal pixtral projection]` dimensions, scalar_nonzero, RMS and
embedding count. An all-zero or nonfinite projection is a failure.
Native GPU execution, numerical output parity, actual image questions,
multi-picture order, near-context image prefill, cancellation, throughput
and long-run memory remain NOT_VERIFIED. Independent root-controlled
real-device evaluation required before enabling production.

## A2 independent Mac native GPU smoke — 2026-12-24

The integration owner ran the exact host-linked candidate above (SHA256
0190f67c8f78115ae5e26182ac668c3d036211db085f655647ee246ed27c8a64) on Apple M5 Max.
This was an isolated **4096-token context**, **DMTP off** run, using the existing
IQ3_XXS base GGUF, original BF16 Pixtral GGUF and unchanged official metallib.
No claim of 256K+vision, simultaneous four-slot inference or production deployment
is made based on this test.

**PASS: actual 448×448 fixture, 30-layer native Metal/MPS vision-to-answer.**

```text
[metal pixtral projection] 448x448 merged=256 embeds=271 scalar_nonzero=786432/786432 rms=0.07743938 precision=mps-fp32->bf16
[metal pixtral] 1 images encoded in 5.042s, 293 prompt positions, 1665024 embedding bytes
INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=metal gpus=1 blocks=40 vocab=262144 chunk=4096 vram_experts=14336/14336 mtp=0 spec=off ... images=1
READY 4096 stop
PP 2 293 5060.8 0.4
PP 273 293 5478.0 49.8
PP 293 293 5591.1 52.4
DONE 22 293 5591.1 267.3 stop 0 0 0
```

- Load 2.98 s; actual image encoding 5.042 s; prompt/TTFT approximately
  5.591 s, decode 267.3 ms, 22 output tokens including stop.
- 256 projected rows plus 15 learned row-breaks = 271 image embeddings
  (1,665,024 bytes); the text IMG_END is separate.
- Decoded answer (independently inspected by the integration owner):
  **“The house is red, the roof is brown, the door is yellow, and the sun is yellow.”**
  This matches the fixture's requested objects/colors.
- 11 OS samples over 8.997 s: pressure level 1 in all, swapout delta 0;
  strict-free first/minimum/last 57.028/7.658/12.961 GiB; observed wired
  3.695→peak 49.687→last 27.492 GiB; file-backed 48.647→51.797 GiB.
  These are system samples across process/model load and exit, not vision-only
  footprint, peak Metal allocation, or measured reclaim. No per-tensor GPU
  parity or actual MPS internal allocation is asserted.

Raw private receipts (basename `vision-direct-0190f67c8f78`):
- stderr SHA256 baa2f087709b9e858c3e230458474ec8f0e9236e441561c360a8aba5fbdba95d
- protocol SHA256 32cc129d450710e055aa9195edcbcb6a25d6a682c1bdbf0d3ef7b30b8d83acf6
- samples SHA256 d82292d44480773aa11a9fc14d625ded217e9f19ab364c7c03c6161150282763
- tokens SHA256 1938311089e357cf9c8d24c175f8025dd0bd4bc5d55b69d7f7353d5869d22868

### Existing managed HTTP integration read-only check

- `terminal/serve/nemochonk_kind.py::engine_args` merges explicit
  `--mmproj` and `--vision-budget-mib` as ordinary user args; the Metal
  memory path does not discard them. `--vision` is a different pack option
  and remains disabled on Metal; do not substitute it.
- `terminal/serve/server.py::_update_info` parses `images=1` as integer
  and the existing native-picture gate uses it. `nemochonk_images.expands_in_serve`
  is restricted to ncx/ncsy, so Metal `strata-nemochonk-serve-0` keeps the
  template's single IMG marker. The existing `image=` GEN keys escape the
  same path characters as native decoding. Existing DONE parser reports the
  actual expanded prompt count and uses it in image request usage.
- The managed preflight only accounts expanded image positions for ncx/ncsy
  and not raw-GGUF Metal. Native candidate's context/geometry/budget preflight
  prevents overflow, but near-context managed max-token admission and error
  classification remain **NOT_VERIFIED**. Do not assume managed HTTP
  acceptance merely from this source compatibility check.
- Multi-image order, OCR, real photo, small/large-resolution consistency,
  FP32-MPS vs reference BF16 layer parity, cancellation, 256K+vision,
  DMTP text after image reset and repeated-session memory are still
  **NOT_VERIFIED** pending independent acceptance.
