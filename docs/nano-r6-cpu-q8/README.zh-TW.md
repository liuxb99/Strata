# Nano Pixtral 原生 CPU BF16/Q8_0 後端候選

從完整Vision A/B與原生CPU exact row helper整合74ba3c3033f3fa04e74d339e0aca577bd30397b3起。Qwen4原生CPU reader模式為參考；Qwen塔與Nano的RMSNorm/SwiGLU/2D-RoPE/merger架構不同，不複用錯誤模型。上游 NCX CpuVision 為 .strata/S8_K或BF16、全BF16 eager FP32 pack、x86 optimized，不能直接拿來載本GGUF。此候選採Mac原生 Accelerate SGEMM，以同一既有 Pixtral source、preprocess、patch、30 blocks、attention、FFN、merger、精確erf GELU、learned img_break、原FP32 intermediate與BF16 final順序。原MPS路徑不改實際數學與結果。

## Backend 契約
- nc_pixtral_cpu_encode_file(source,path,budget,threads,embeds,geometry,err,stopped,progress) 同步、1/2/4 workers；不建立Metal device/queue/buffer/CB、不接收Metal objects，完成後只publish BF16候選 rows，錯誤或取消保持原輸出。Caller負責共享/retained rows lease與動態安全門檻，CPU完成不得偽稱GPU fence；正式整合由另一獨立修補進行。
- Native Apple BLASSetThreading / BLASGetThreading 為 macOS15 per-thread TLS（本機SDK thread_api.h文字核實），每個shard要求SINGLE_THREADED，結束恢復原值；GCD同步join，1/2/4 disjoint row shards。失敗不提交partial結果。No persistent workers、no nested unbounded BLAS pool；OS/driver工作區須實測，不能只用邏輯估算冒稱實體峰值。
- Linear讀GGUF row tile128 output channels，BF16/packed Q8原wire僅當次 tile讀取→canonical decode至FP32，最多128 input rows每次BLAS，直接寫私有結果相異行；全部完成才swap。QK/PV per-head 128 query rows，完整K/V，保留一個score tile，不擴full NxN×16。沿用CPU row的exp(float)、原double順序、float除法。FP32 BLAS可能與GPU FMA reduction不同，必須真影像與LM logits驗證，不能假bitexact。
- Cancellation在每個BLAS和讀取tile前後、每head及既有layer boundary檢查；待同步workers結束再return，不能提前release。Q8 GGUF嚴格允許原212 BF16矩陣全部統一改Q8_0 block32/34B scale+data，65 F32與名稱、形狀、metadata不變；混合/其他格式/尺寸/overlap拒絕。GPU支路明確拒絕Q8，不做Q4。本機原BF16文件不改；獨立衍生由另一代理建立，未載權重前不宣稱Q8可用。
- 保留現有 nc_pixtral_forward_plan 及 linear staging上界（包含CPU不需的GPU input copy/result tile及64MiB額外reserve，Q8 raw較小，不放寬）；CPU內部BLAS workspace與整機實際footprint需測。真正payload BF16 3,375,460,352 B（3.143642 GiB），Q8理論1,827,172,352 B（1.701687 GiB，含F32及block scales），非實測RSS/free。

## 小型原生測試已執行
- test_nc_pixtral_cpu.cpp 編譯與實際CPU fixture exit0；1/2/4 workers 同dyadic CPU獨立積和 oracle、轉置/步幅、TLS restore、Q8 signed bytes/非有限scale/非法shape、16head attention、取消/非有限不publish。
- 初次fixture exit134為expected expression signedness（unsigned r使負數期待成大正值）；修正測試的 int(r) 且原decoder未改，重測exit0；原失敗log保存，不算CPU實作修復或權重誤差。
- test_nc_pixtral_source.cpp 實際原BF16 GGUF header277 tensor、65F32/212BF16、普通PNG、2D-RoPE/normalize/shape controls exit0。更新同一fixture至可處理Q8原生header；實際Q8衍生待真檔完成。只讀header，未載payload。
- nc_pixtral_forward.mm 及新bench CPU ObjC++ syntax exit0；未完整模型CPU/GPU實測，未部署。構築輸出用既有官方metallib，build_mac 標準link新增framework Accelerate。
- bench_nc_pixtral_cpu.mm 新獨立mmproj-only CLI requires --execute; 使用原2GiB budget、壓力正常、swapout不增、TERM/INT cancellation，既有安全採樣保留；報wall/CPU tiles/sampled phys_footprint/rusage RSS peak、source type、shape/bytes；O_EXCL output不覆寫，需總整合維護安排。CPU本身無Metal調用。Compile/link命令（macOS15+, 現有toolchain）：

    D=engine/src/nemochonk/pack/metal
    clang++ -mcpu=apple-m1 -std=c++20 -O2 -fobjc-arc -x objective-c++ -Wno-deprecated-declarations -Iengine/include -I"$D" -Iengine/third_party/zstd-dec "$D/bench_nc_pixtral_cpu.mm" "$D/nc_pixtral_forward.mm" "$D/nc_pixtral_linear.mm" -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate -o bench-nc-pixtral-cpu
    # Only root after workload/resource admission:
    ./bench-nc-pixtral-cpu --execute ORIGINAL_OR_Q8.gguf SYNTHETIC.png NEW.bf16 4

## 真實驗收順序
同圖、seed/prompt、CPU 1/2/4 workers先BF16；比較原Metal BF16全embedding與LM首token logits、真值OCR/QA及延遲/資源。控制GPU queue條件，再只改BF16→Q8格式，原圖與metadata固定，比CPU BF16同條件，記錄完整embedding與logit/greedy品質退化、latency、峰值RSS/phys、OS pressure/swapout、真量化payload讀取。Q4不在本輪。正式合併前執行4槽長文本並行，驗健康、CPU線程公平、lease、stop/failure與後續請求、UI/Monitor。不得把CPU原生compile或合成核通過說成真模型PASS。
