# K0 + F1 standalone 真權重 exact-width selected GDP 追加證據
獨立源碼 da0f961c336dd4840457f8bae50900b19d75486d 基於 K0 ed524f6，source patch 精確套用檢查 PASS（排除機器私有 runner 與歷史 README，原 README另存）。combined shader ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8。原先 K0/F1/F1-real/K1 包不變。
兩組 actual Exit0、stderr空，root guarded verifier exact byte source 獨立重播 PASS，parser 負對照16及正例1再測 PASS。width fixture 32 cases／33792 words 專用/通用確切、guards、weights unchanged，no model；real 256 measured samples、144 row hashes、32 sampled historical exact FP64 oracle；六個真 Q8 GDP layer0 matrices 60475392B，synthetic input，same-M bits exact，no full model。無重新下載或量化。兩組資源 pressure1 idle swap0，width minFree 22.214 GiB、real 22.661 GiB。

| M | new generic p50 | new dedicated p50 | new reduction | new generic/ded p95 | prior fixed-width p50 generic/ded | prior p95 generic/ded |
|--:|--:|--:|--:|--:|--:|--:|
|1|0.13456|0.13017|3.27%|0.24638/0.20812|0.09190/0.08896|0.10688/0.09508|
|2|0.13746|0.12723|7.44%|0.29400/0.26704|0.10244/0.09279|0.11033/0.09579|
|3|0.15150|0.12888|14.93%|0.37600/0.36325|0.11352/0.09721|0.11962/0.17925|
|4|0.17990|0.14052|21.89%|0.46379/0.49558|0.12602/0.11071|0.38208/0.45129|
|5|0.21677|0.18063|16.67%|0.60879/0.54142|0.14481/0.12548|0.46275/0.43875|
|6|0.30075|0.21298|29.18%|0.68887/0.54400|0.16521/0.14871|0.46337/0.21375|
|7|0.35029|0.26504|24.34%|0.83067/0.59721|0.18523/0.16906|0.23050/0.17317|
|8|0.41729|0.34579|17.13%|0.93171/0.73617|0.20340/0.18717|0.20738/0.19092|

All GPU times ms；同一 run per-cell paired arms 有相對 median 改善，並非每 cell 尾延遲改善（例如 M4 dedicated p95高於 generic）。新 run 的**絕對** p50/p95顯著高於先前 F1 fixed-width 獨立 run，M8 new generic .41729 vs old .20340、ded .34579 vs .18717，尾延遲 .93171/.73617 vs .20737/.19092，故不同時段/候選不可直比宣稱整合提速、不可 extrapolate to tok/s。原因 NV，需同窗重跑對照（若後續授權）；不指認 CPU/GPU/thermal 源因。
完整模型、C0-C7、混槽DMTP、正式服務、全部 layer eligibility NOT_VERIFIED；R8-1 failed gate remains. No production changes.

Reproduce offline: PYTHONDONTWRITEBYTECODE=1 python3 source/verify_guarded.py width (or real). Both exact verifier and parser source; verify.py additionally joins source pins and compares replay bytes; SHA256SUMS. Native runner 原 private path assignments 三處替換為 env K0F1_SOURCE_ROOT/K0F1_BUILD_ROOT/K0F1_EXISTING_MODEL；portable 未執行，原 runner SHA另附；其他 guard unchanged. Raw receipts and source exact, no private absolute paths, model, credentials, binaries. No GPU needed to inspect.
