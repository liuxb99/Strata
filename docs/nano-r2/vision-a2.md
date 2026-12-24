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
