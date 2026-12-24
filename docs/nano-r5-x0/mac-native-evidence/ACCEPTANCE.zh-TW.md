# R5-X0 Mac 真機 standalone 驗收

測試候選 75d40f3f952fd70386ec3901f6d0f013b45a5e7f，X0 executable SHA256 7b11e8a287bf33879a92117b5324205523de79127cae4fa39ed03e870efa8b8f。Mac維護獨占，指令 x0-metal --execute，rc=0、2026-12-24T12:18:48Z→12:18:50Z，原Nano R1還原收據12:19:51Z。獨立重算原始log 156/156 valid（147 serial,9 split），所有期望重複與GPU時間完整；fixture有逐lane正確性檢查。收錄原始standalone數值，不含模型權重、正常請求、配置或憑證。

## 真實數據（M5 Max，此 tiny dependent workload）
每組7次中位數，單位µs / CB：

| lanes | N | CPU encode | commit | wait | GPU span | wall |
|---:|---:|---:|---:|---:|---:|---:|
|1|396|61.291|4.167|1582.458|1418.917|1632.792|
|32|396|54.833|2.000|728.417|551.000|801.459|
|3072|396|51.958|2.042|660.792|466.375|715.959|
|1|425|66.166|3.417|1734.125|1455.292|1787.958|
|32|425|67.750|1.917|737.750|588.875|811.000|
|3072|425|70.083|1.792|683.291|497.542|756.125|

七個dispatch count中位數，獨立OLS重算：

| lanes | slope µs/dispatch | intercept µs | R² |
|---:|---:|---:|---:|
|1|3.577736|-6.356319|0.999562|
|32|1.373647|2.314442|0.999970|
|3072|1.325452|-22.328966|0.995749|

64個分離CB、逐dispatch提交且等待的負控制，每dispatch p50 encode 2.190、commit1.249、wait127.661、wall131.475、GPU span2.861 µs。說明頻繁切CB/fence成本遠超原始tiny GPU work；個別中位數不可直接相加。

**判定：standalone GPU fixture PASS。實際主模型 δ、每回合425及模型速度仍 NOT_VERIFIED by this fixture。** Slope 含tiny operation、serial dispatch dependency以及GPU span內部空隙，與真模型複雜kernel並不等同；1 lane比32/3072慢反證不能套單一固定成本。wall-minus-GPU包含CPU encode/commit、GPU queue、喚醒，不能全歸固定dispatch。負intercept表示普通線性擬合近似而非物理負延遲。真模型X0/X1需獨立原生per-RID trace並驗kernel-level timeline。

重現原始證據重算：
    node docs/nano-r5-x0/mac-native-evidence/analyze.mjs

原始完整記錄之SHA見下方。未改main/8080。

原始standalone log SHA256：

d65c9e7d1c233eb2cb26308a9d477088cc864d94f478afbd8323e12bf943c2f8  dispatch-x0.raw.txt
470682e89b8adeb5a10f4eddb4d246d9acbaa0aa489eea8b225d7bd4349d4106  analyze.mjs
c238ba95948acbccf9933eb062a83dddc0b1505ce57d3c78b84656a63d37ac11  independent-summary.json
