# RDC Metal DF2 fused verification

M5 Max, greedy, 512 generated tokens/request, 8192 context, 8-row verify cap. Experimental opt-in; no production switch.

| Lanes | Serial t/s | Fused t/s | Gain | Output SHA256 matches |
|---|---:|---:|---:|---:|
| 2 | 102.06 | 116.03 | 13.69% | 4/4 |
| 4 | 92.41 | 132.44 | 43.33% | 8/8 |

Build and diff check passed; QSA existing CPU tests 30976 + 704 passed. Layerwise GPU numerical parity and 16-row capacity are not verified. All measured requests reached the reasoning token cap; final-answer quality not tested.
