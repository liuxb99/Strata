# R3 Q8 原生 Metal 純矩陣合成驗收（2026-12-24 19:37:01 UTC+08）

本次唯一受控維護窗由總整合執行 GPU，獨立代理唯讀核對、歸檔，不重跑、不載模型、不改現役。原始 log 946B 及 rc 2B 逐位元複製到 `evidence/q8-cohort-20261224/`，兩份 SHA256 重算一致。`maintenance.sh:59` 的該 fixture 調用已查對：

```
./test_nc_q8_cohort_metal --run-metal /approved/existing/nc_kernels.metallib
```

- Fixture source `8a3960f7fa7885a843faf2bdb73fdfd8da462115`；主要原生 Metal kernel 源仍 `f32a0c8185cb9831a12135ede268150acfd88c2f` 不改。
- 執行 binary SHA256 `7684b64eb9e2391700e9ea76212e72fa087eba9c32b4b6c5e1621779b6d9aa3a`；固定 metallib SHA256 `3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba`。原檔皆重算相符，維護窗來源同 SHA。退出碼0。
- 執行內容為單次合成 Q8_0 1024×3072 純投影（3,342,336 B），四個獨立 FP32 input，現有 `nc_gemv_q8_0_1..4`。沒有載入真 LM head 或任何模型。既有 CPU 5/5 與 host compile PASS 保留。

## 實測結果

60/60 ordered subsets，bit_diffs=0，CPU dyadic oracle numeric exact，source/guard未改，錯列負對照通過。故「本合成 fixture NT1→NT2/3/4 native GPU pure projection bitwise parity」PASS。

| N | A GPU p50 ms (N 次 NT1) | B GPU p50 ms (一次 NT-N) | A/B p50 比 | A GPU p95 ms | B GPU p95 ms | A host p50 ms | B host p50 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.064417 | 0.036125 | 1.783× | 0.106875 | 0.041208 | 0.551000 | 0.280584 |
| 3 | 0.094417 | 0.040958 | 2.305× | 0.151667 | 0.042542 | 0.804917 | 0.271375 |
| 4 | 0.123917 | 0.045292 | 2.736× | 0.150834 | 0.045917 | 0.953250 | 0.249958 |

10 paired reps per N。NT4 GPU p50 比為 2.736×，時間減少約 63.45%；這是分別取 A/B P50 後的比例，非每次 A/B 比的中位數。Host harness 包含 CPU gather、來源 guard驗證及回讀，不等於正式推理延遲。A 的多次 kernel sum 與 B 的一次是固定工作量，而非同時運行的四槽。只計了 logical weight bytes（NT4 13,369,344→3,342,336B），未取得DRAM硬體計數器，不宣稱物理頻寬節省量。

## 裁決及下一步

- PASS：本合成數值正確性、相同工作量的 GPU 及 harness 時間下降。
- NOT_VERIFIED：真實 LM head 262144×3072、不同 Q8 scale/動態範圍、整模型decode、真實DDR/UMA頻寬、持續四槽公平性、每槽KV隔離/故障恢復的 device row batch、DMTP、正式服務性能。不得由 2.736× 外推 Nano 四槽真實速度。保持 `device_row_batch=0` 和現有原生服務不變。
- 下一個最小隔離候選：無狀態 LM head **相同真實形狀** 的合成 Q8 tensor / 有代表性 activation，諸 scale、符號、接近 argmax tie、1e-6 到較大有限值；按資源預算決定是否試真 tensor 不載整模型。真 shape 262144×3072 的權重 855,638,016B（約0.797GiB），不是此次允許立即配置的3.34MB；須另待總整合安全維護批准、量測峰值及錯誤回收；沒有在本輪配置或執行。要求同一權重、逐行 logits bitwise、argmax、錯配反例。若數值改變，保持正式原路徑，不降標準。
