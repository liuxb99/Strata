# Offline Pixtral Q8_0 conversion candidate

Research only; no inference, deployment, quality, or speed claim. Source and output paths must differ, destination must not exist.
Uses the existing Strata reference scalar ggml-derived Q8_0 quantizer (engine/src/quant/act_ref.cpp, source upstream attribution preserved). BF16 only converts valid 2D matrices with K divisible by 32; F32 tensors copied byte-for-byte. GGUF metadata order and binary values preserved except general.file_type=7 and general.quantization_version=2 (added if absent); tensor name/order/dimensions unchanged; tensor offsets and types updated.

Build one host job:
```sh
clang++ -std=c++20 -O2 -fno-fast-math -Iengine/include tools/nano-vision-q8/convert.cpp engine/src/quant/act_ref.cpp -o /path/to/unique/convert
GOMAXPROCS=1 go build -p 1 -o /path/to/unique/audit tools/nano-vision-q8/audit.go
```

Use `convert --plan INPUT` to validate bounded header; `convert --convert INPUT NEW_OUTPUT` to write a fresh isolated artifact. Partial output is intentionally retained on failure (never accepted). Independent audit (separately implemented Go parser + FP16 analytical decoder) must pass before use: `audit INPUT OUTPUT`. It verifies metadata values/order, tensor directory, types, shape, range and non-overlap, F32 byte identity, and every Q8 block scale/code/error against mathematical bounds accounting for FP32 rounding. This is quantization correctness, not actual Vision quality.

Synthetic fixture: `audit fixture NEW_INPUT`; run converter/audit. Tested 3 blocks including zero and ±127, metadata array, added quantization_version, F32 raw bytes incl negative zero. Audit F32=1/Q8=1/blocks=3 maxabs0.001953125 relL2 3.48235409e-05, worst bound ratio0.97707. Overwrite refused rc1. Mutated F32 byte negative rejected rc2.

Actual existing Nano BF16 header-only plan: 65 F32, 212 eligible BF16 matrices, input 3375478720 bytes -> Q8 output 1827190720 bytes, aligned header18368 and alignment32 unchanged; reduction 1548288000 bytes (=45.868% file bytes). Actual conversion, independent complete audit and model OCR A/B may be performed only in separate coordinated safe window.
