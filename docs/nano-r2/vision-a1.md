# Nano Metal Pixtral A1 (source, not inference)

Base: 0e7a2bd979e5c27db4ea7c7ecaef2131cbfdf45c. Actual existing GGUF:
mmproj-NemoChonk-Nano-95B-A7B-BF16.gguf, 3,375,478,720 B,
SHA256 89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd
(previous receipt, not rehashed here). Read header only: first tensor at byte
18,368. 277/277 tensors matched exact shape/type/span/nonoverlap; F32 65
(72,445,952 payload B), BF16 212 (3,303,014,400 payload B).

- Existing GGUF CPU/CUDA config, bicubic preprocessing, RMSNorm/2D-RoPE
  factored verbatim to shared host header. CUDA graph unchanged, CUDA
  compilation NOT_VERIFIED locally.
- Strict-small-header opt-in of existing NcGgufDir, not a new parser. Bounds,
  duplicate names, invalid alignment, unsupported dtype, exact schema and
  overlap checks. Default prior GGUF reader path unchanged.
- Actual GGUF token plan matches nc_mmproj.hpp (learned image-break between
  rows + final language IMG_END id13). NCX .strata image token grid differs;
  not interchangeable. Native geometry uses official nearbyint under default
  round-to-nearest. Ordinary PNG 64x64 ->84x84, 36 patch,9 merged,
  11 image embeddings, 12 positions including IMG_END.
- Optional native MPS projection primitive uses existing row-major X*W^T,
  FP32 activations and exact per-tile BF16 widening. Only a max256-output-row
  tile of one tensor is read/widened, no whole-weight-file expansion, no
  new metallib. Caller owns a matching MTL device/queue and explicit staging
  budget. Actual GPU execution, numerical parity and throughput NOT_VERIFIED.

## Mac native host evidence

From repo root (outputs in an isolated evidence directory):
```sh
clang++ -std=c++20 -O2 -Wall -Wextra engine/src/nemochonk/pack/metal/test_nc_pixtral_source.cpp -o /tmp/test_nc_pixtral_source
/tmp/test_nc_pixtral_source "$MMPROJ" app/desktop/src-tauri/icons/64x64.png
clang++ -mcpu=apple-m1 -std=c++20 -O2 -fobjc-arc -x objective-c++ -Wall -Wextra -c engine/src/nemochonk/pack/metal/nc_pixtral_linear.mm -o /tmp/nc_pixtral_linear.o
```
Actual commands exited 0, no warnings. Metadata-only ordinary PNG fixture,
constant RGB normalization, shape/geometry and RoPE checks, exact BF16 tile
probe and insufficient-budget rejection. Seven isolated sparse malformed
header copies rejected (duplicate/outside/overlap/shape/truncated/type/
unaligned), exit 0 in --reject mode. No model payload, no GPU dispatch,
protected services untouched. Full encoder and embedding injection not yet
connected in A1; do not expose a vision capability yet.
