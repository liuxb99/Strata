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

## Actual offline conversion / audit, 2026-12-24

- Model source 3,375,478,720 bytes, candidate 1,827,190,720 bytes. Source SHA before/after exactly identical. Candidate SHA in evidence manifest. No original modification, no model execution, no GPU or 8080 changes.
- Conversion printed complete marker and 277 tensor receipts; /usr/bin/time -l recorded 1.64s elapsed, 1.34 user, 0.23 sys; time wrapper returned rc1 because sandbox denied sysctl kern.clockrate. Converter exit status alone is therefore NOT_VERIFIED. RSS peak NOT_VERIFIED. The independently parsed finished file passed full audit, exit0 in 7.25s.
- Independent audit: 65/65 F32 tensors byte-identical, 212/212 Q8_0 matrices, 51,609,600 canonical blocks; max absolute weight error 0.0115356445, aggregate weight relative L2 0.00570606074, worst quantization bound ratio 0.999984741. No overflow/nonfinite/out-of-bound code. This is a weight-domain result, not embedding/OCR/runtime accuracy.
- Root confirmed pressure=1 before/after, four resident slots unchanged, swapout same; 48 GiB disk remained. File cache may retain read pages; this is not physical peak or memory-release evidence.
- Raw evidence in docs/nano-r2/evidence/vision-q8-converter-20261224/. Large model files stay local, not in Git.
