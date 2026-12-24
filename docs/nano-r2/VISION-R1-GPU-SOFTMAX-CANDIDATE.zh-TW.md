# Vision R1：native GPU softmax / attention fence 合併候選（預設停用）
基準 f82acf7df05290a1d03c55067c29e0d6865b24a8；R0獨立調研83c379fb8fbe58137a73d04d3dee097ee4fd7a7a，父級提供同硬體真實800×450 code 圖，實際812×476（58×34=1972 patch）：20720 CB、wall10.850s、wait4.399s、GPU1.101s、CPU softmax3.585s。歷史560×700才是N2000；兩路長文同時GPU競爭時114.293s，不是單純kernel時間。兩個形狀與請求不可混為同一實測。尚未對本候選作同模型圖像實機測試。

## 源碼
- 原版 `nc_pixtral_forward.mm:attention` 每head、每最多128 query tile：MPS QK FP32→wait→CPU stable softmax (float exp/double accumulator)→MPS PV FP32→wait。原來所有30層16 heads，N=2000時7680 attention tiles，15360 attention CB。
- opt-in `NC_PIXTRAL_GPU_SOFTMAX=1`：同一個已存在的有界score tile，原MPS QK→獨立native source-compiled Metal FP32 stable max/exp/Kahan local sum+SIMD reduction→原MPS PV，合併同CB。每tile仍有完成fence、非有限flag在host檢查後才讀出CPU結果。來源compiled with no-fast-math，不修改官方metallib或量化/權重/影像resize/prompt/生成，保留FP32；GPU reduction不等於CPU double累加，必須獨立驗數值。預設unset或0仍走完整原host softmax。未知env值報錯，不悄悄fallback。
- N1972與N2000的ceil(N/128)同為16，理論CB均降7680，其它CB不改，從20720→13040（當R0測試基準其餘路徑完全同時）；**不是實測時間或峰值**。新增4B顯式fault buffer，未建立整張attention矩陣；實際Metal對齊、PSO runtime compile、MPS私有workspace與峰值未驗，原2GiB/Vision安全預算不改。
- `timing.gpu_softmax_tiles` 實際成功融合tile count；GPU時長包含QK、softmax、PV，host softmax time只對原路徑有意義。未量每個GPU kernel timestamp，不應用0 host_softmax冒稱GPU耗時0。
- Cancel在tile前後：原版在QK與PV中間有額外CPU cancellation點，此候選等待整tile的fence再檢查，不會提前讀取/釋放資源。必須驗取消、長圖、壓力與Strata正常。

## 建置與驗收
- Native standalone Metal softmax fixture已host link及父級獨立GPU執行PASS (rc=0)：N=1,31,128,256,257,1024,2000,5624,12100，每種7列含極端正/負值、均勻、嚴重underflow，另NaN/+Inf/−Inf反例；max abs與row sum固定2e-6 fixture界限，不代表正式模型門檻。實機全部9種shape與非有限反例通過；N2000 max abs=9.31322575e-10、max row sum err=7.04896053e-08；全shape最大abs=2.98023224e-08（N31），最大row sum err=8.39593213e-08（N128）。fixture binary SHA e6430a53dd666534980cd8bbf219ba02ef681cedb6323a8d51f173ee284f4d27，原log SHA3933bbd1af270fd6291fe0ee7a1d10daa128f98ff39752b42d02179c42d88783；另附逐行fixture receipt。
- 完整native host build exit0；binary SHA3aff99a221001bab4a96fdf33b4ef94b24e199251e4e885374270642c2538889，官方metallib SHA3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba一致。
- mmproj-only `bench_nc_pixtral_mps` host link exit0，binary SHA2b17a62e79a7cf8cdfde08c8f972a81a8c65b632ec17368b22d06961f5b7bc07。採同binary env=0/1，沿既有idle/pressure/swapout正式門檻，至少同圖448、800×450（實際812×476/N1972）、560×700（N2000）、1024，重複3次各模式/冷熱區分；原始BF16輸出逐byte核對及shape/embeddings count，記錄cos、relative L2、max abs、差異元素、真OCR/圖像回答及取消。任一差異不可稱bit-exact，不能因快而放寬既有品質標準。
- 小型standalone GPU fixture已PASS；完整實際Vision模型、GPU串接MPS QK/PV、BF16一致、服務驗收與性能改善仍NOT_VERIFIED（本輪子代理未啟動任何GPU作業）；父級統一安排獨立安全實測。無效方案不上正式主線，rollback仍為原binary或env unset/0。

重現host命令：
```sh
D=engine/src/nemochonk/pack/metal
clang++ -std=c++20 -O2 -fobjc-arc -Wno-deprecated-declarations -framework Metal -framework Foundation "$D/test_nc_pixtral_softmax_metal.mm" -o /tmp/pixtral-softmax-fixture
# GPU fixture只由根代理在安全窗口執行
# 完整host: NC_PREBUILT_METALLIB=<既有官方artifact> NC_PREBUILT_METALLIB_SHA256=<sha> OUT_DIR=<獨立新目錄> OBJ_DIR=<獨立新obj> bash "$D/build_mac.sh"
# mmproj-only benchmark同一binary，父級沿既有idle矩陣許可執行；禁止未核資源自動執行。
```
