# R5-X0 Dispatch 固定成本量測 fixture（尚未運行GPU）

來源：Claude R5 @95160cd68f8b2029b5fd613b71a53d0f4f9fb272，Nano R1 f32a0c8185cb9831a12135ede268150acfd88c2f。
R2 e3091dec19df7a5cd4ea2713a4d3e22f2f6736fd 已提供真實RID每CB的 CPU encode/commit/wait/GPUStart/End及實際explicit dispatch count。它仍不能分離單一CB內每個kernel active time；R5模型的396/425與0/2/4µs只是估算。舊 `bench_dispatch` 量一組1000個相依relu2 tiny dispatch、只報GPU span平均，非純CPU/固定δ，且經model engine entry。此次獨立單一小fixture無模型。

## 設計與安全界線
- 只有 `--execute` 才建立 Metal device（無參數退出），不啟動服務、不載模型或官方引擎。
- 3種tiny uint workload（1、32、3072 lane，每次讀寫同一格，最大12KiB Shared buffer）；相依 serial encoder，N=1/16/64/256/396/425/1024，7輪交錯升/降序、每shape暖機。
- 逐格驗證結果等於N，CommandBuffer completed且GPU timestamp必須有限有效。每次分列CPU encode/commit/wait/wall與GPU span，不混時鐘軸。另有N=1/16/64、每dispatch一CB一fence的 bounded control，總GPU span為各非重疊CB加總。
- 以各N的GPU span median回歸 intercept/slope/R²；slope是**此 tiny dependent workload 的 dispatch＋操作成本 proxy**，不是Nano model實際δ，亦不能由CPU wall−GPU總值直接算純δ。CPU編碼只bind同一PSO一次，實際模型每dispatch切換PSO/resources更多；不能將此host benchmark直接套模型。
- 真實模型δ仍須受控單路trace，使用Metal System Trace的逐kernel active時間和同CB gap，對照R2實際dispatch count及CB phase，分CPUsegmentation/submit/queue wait、GPU active span/internal gaps，避免把GPU queue競爭算固定δ。多槽GPU busy用區間聯集。Ultra硬體未有實測，不作性能承諾。

## 驗收
CPU arithmetic fixture PASS：已知synthetic intercept/slope/R²、degenerate/invalid input與無效GPU時間拒絕；**synthetic values不是測量**。Standalone ObjC++ syntax-only PASS。未link或運行GPU，真实δ和模型速度 NOT_VERIFIED。

## 重現
```sh
D=engine/src/nemochonk/pack/metal
clang++ -std=c++20 -O2 -Wall -Wextra -Werror "$D/test_nc_dispatch_x0_host.cpp" -o /tmp/x0-host
/tmp/x0-host
# 僅編譯；須由root安排安全的獨占實機後才執行下行。
clang++ -std=c++20 -O2 -fobjc-arc -Wno-deprecated-declarations \
  -framework Foundation -framework Metal "$D/test_nc_dispatch_x0_metal.mm" -o /tmp/x0-metal
/tmp/x0-metal --execute
```

## CPU證據 SHA256

```
19a8737afd61e947b5313a07fe1bae2eabb7c8572d9e8d1029470bb6589e382e  host-test.log
cf58f46be63db82fa9652675cdda3a11eb0aff4506e6d895a3519491ff1b4200  metal-syntax.log
77e97bc222cb8354eb442f979d3308d10766e8759910f357118e5014744c89b3  test-x0-host
```
