# R8-1：同槽 1–8 列 verify 核心隔離候選（未達 GPU gate）

基準部署原始碼 84ee8fdb5f7c7a422acbbdbc7d65ffdc168d2ef9；R8-0 隔離原生 X0 harness 9d9acf587ead1db7f814397f8b83ea45df74252d。Claude 研究 d3200705ba83870ded687b8415a24ba728fb7f24（docs/research/nano-r7-xslot-throughput）。不改正式服務、模型、KV、DMTP 演算法。此候選無 XSV 跨槽接線，只允許同槽離線 X0。

## 風險與修補

- F1：SMGRP 64→80（同組 ABI 24 bytes，實際 16KiB Metal page rounding 不增單獨頁數）；所有組每一 pair 只寫一次。
- F2：新 nc_route2_dedup_xsv8 與 nc_moe_dedup_small_xsv8；80 pair 容量，最新同 expert 組滿4後開新組，沿用 HIP 分裂規則；舊 kernel 原封不動。新 router 對非有限輸入及 winner 越界設 sticky SMMETA[1]，安全 idx/weight=0、不寫組，目標前向完成後 host 拒絕；非正式服務可用路徑。
- F3：只將新 typed IQ3_XXS/IQ3_S 且 Q8_0 shared expert 路徑擴至 NT8。其餘 plain/RP/generic raw-IQ 仍舊 T<=4，禁止 opt-in 調用；不是宣稱泛型全解。新共享 expert 固定 NT8，ragged 前後使用同一 Q8 specialized FMA 並檢查真實列數；不使用未初始化 inactive row。
- 背景 P0：原 nc_gemv_q8_0<NT> 只檢查 store 的 p.M，NT8 必須額外 guard load。新 Q8 NT8、泛型 fast GEMV／multi-GEMV XSV8 專用符號（舊編譯 template XSV=false）；FMA branch 對 full/ragged 一致；K 256 倍數，真實 stride/buffer 範圍檢查，multi jobs<=6。
- 只開放 NC_R8_XSV_NT8=1 在 x0-forward-r8 且 pinned 新 exact-source metallib SHA256。拒絕缺 pin、原官方 SHA、啟用 serve/slot/model debug、非 Q4/4K 上限/256 TMAX。R8-1 golden/prefix 仍使用舊路徑，target 才開 xsv_nt8；同槽實測範圍 pos 8..15，並非 4K 或 256K 真實長上下文。
- R8-1 目標 T8 <=30ms 是停止門檻，不以 source/compile 推論速度；批次不變性、逐槽 state/KV/Ring、多槽服務全 NOT_VERIFIED。

## 實際已完成（CPU、host compile）

實際抽取新 shader 兩組 grouping body 的 CPU C++ 回歸 200,016 cases 逐項匹配 Claude/HIP 參考；guard、安全範圍、全部 pair 各一次，負控制 invalid count/ID。舊 drop 119,593、>64組 14,280 是有刻意極端重複分布的測試，不是真實模型 route 機率。

Host ARM64 compile PASS：6bc666a4726ddd022d369b6b186e342ab6bd0c418d9a6768fc2797f09c7e1b79，沿用官方既有 metallib 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba 僅證 host link，不能執行新版 XSV shader。實際 CLI --version PASS，opt-in 無 pin/舊官方 pin/serve 均拒絕 rc2，未載入模型。

本機無 offline metal / metallib 工具（xcrun --find exit72）。完整新版 metallib 編譯與 GPU 驗證 BLOCKED。準備 exact-fragment runtime MSL standalone diagnostic，host ARM64 編譯 PASS，尚未執行。含 K1–K4（40 Q8 cases M1..8，acc/activation、非 dyadic、同 row 跨形狀；10k 真 native group 測試及40 route cases，tie、fixexp、NaN、guard/invalid negatives）。不是 K5/K6 IQ3 shared/routed specialist、不是同版完整 metallib shader、不是 production。runtime library compile language4.0/fastMathEnabled=NO；是否等同 offline -fno-fast-math 尚未驗證。另有 MSL4 header/type capability compile-only probe，不 dispatch。

## 重現（只 CPU 或 host 編譯，不自動載入模型）

取得 d3200705 的 docs/research/nano-r7-xslot-throughput/proto/nc_xsv_group.hpp 原始碼，保存到新 TEST_DIR。以下所有輸出路徑需全新隔離目錄；runtime 步驟須另行資源門檻及授權。

```sh
D=docs/nano-r8-1
S=engine/src/nemochonk/pack/metal/nc_kernels.metal
python3 "$D/extract_group_test.py" "$S" "$TEST_DIR/group_source_cpu.cpp"
clang++ -std=c++20 -O2 -Wall -Wextra -I "$TEST_DIR" "$TEST_DIR/group_source_cpu.cpp" -o "$TEST_DIR/group_source_cpu"
"$TEST_DIR/group_source_cpu"
python3 "$D/extract_subset.py" "$S" "$TEST_DIR/r8_runtime_subset.metal"
clang++ -std=c++20 -O2 -Wno-deprecated-declarations -fobjc-arc -I "$TEST_DIR" "$D/r8_runtime_subset_fixture.mm" -framework Metal -framework Foundation -o "$TEST_DIR/r8-runtime-subset-fixture"
clang++ -std=c++20 -O2 -Wno-deprecated-declarations -fobjc-arc "$D/msl4-capability.mm" -framework Metal -framework Foundation -o "$TEST_DIR/msl4-capability"
# 以下只在獨立安全窗口經明確授權，不得與大型 GPU 任務或第二模型並發：
# "$TEST_DIR/r8-runtime-subset-fixture" --run-subset-metal "$TEST_DIR/r8_runtime_subset.metal"
# "$TEST_DIR/msl4-capability" --compile-library-only "$D/msl4-capability.metal"
```

## Source and receipt SHA256
b730d748f679d4abba3a6836e90b335855773d2840531f5fef0cdcb2aeea55fb  group_source_cpu.cpp
8f25be7386561b933fafa5ad5f16af307fdeef2c570deeeec1834a98b01bfdff  cpu-test.log
0a1d029b0f01e17c4d1b2d6cbf053f19f7f38674e6408d79ff24a60e36ab68f9  r8_runtime_subset.metal
7315d84930671e263357a1400ed900309d69bf627eddf7edd1e92c0162ee2b67  r8_runtime_subset_fixture.mm
4d75bed5b7def99004a99f322a655dde9f78e311411d415edf4f342e3c9430ba  r8-runtime-subset-fixture
40039cfec3e64a5f40c9cedb7071110d25ca6ce9344ba461cce9712b50c9eafb  msl4-capability.metal
c2ad80c73e1cc08ca7b4d821bcde9e842818548a5008548113065ed8d9f4d7b5  msl4-capability.mm
25ecc69e1eed795f2360d343e72b50d2231d6e45c2ce551455b0e16e27a4a6c3  msl4-capability
