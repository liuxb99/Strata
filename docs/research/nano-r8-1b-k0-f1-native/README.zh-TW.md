# K0 / F1 原生 Metal 小型合成驗收證據
本包為兩個獨立候選，禁止直接將兩補丁相互合併。基準 commit c55db3550667396df8696e7bf06d07d56de16cf5；K0 ed524f6c4aa9a51d42aa0074f347d75d4035ba34；F1 df4246cba36e1ec2f927d96e9d4abcc27e47ab30。兩個精確 Git diff 分別對基準 `git apply --check` 通過；候選 source/docs 原樣保留，內部較舊「未執行」狀態由本份新實測收據補充，不覆寫歷史。不含模型、個人機器路徑、設定、憑證或可執行二進位檔。

## 實測 2026-12-25（UTC 2026-12-24 16:36）Apple M5 Max
全部實際 native Metal 合成 fixture Exit0、stderr空白、壓力1、運行/排隊0、Swapout零增量。
- K0 width：generic8、routed20、shared32、multi8、獨立 scalar 1280，batch exact、guards PASS。舊 T1 對照為 exact runtime MSL 重編譯，非官方 offline metallib 比較。
- K0 canonical：32 routed／16 route，canonical 0 bitdiff、max0；舊 grouped 負對照45260 bits、max8.58307e-6，legacy R4/R2 負對照155020。W1 exact deployed R4 / W2 exact deployed R2；整模型第一差異與完整 C0–C7 NV。
- K0 DSA：20 cases，synthetic actual context9..2056，split32 batched vs sequential exact，split16 負對照195360 bits；guards PASS。真正長 context 32K、128K、250K 以及混槽未驗。
- F1：32 cases（1/2/4/6 jobs × M1–8），33792 FP32 words，專用 Q8 與 generic exact、output guards、weights unchanged。未驗真模型所有 projection 實際 eligibility、吞吐。

實際 full-model R8-1 ON 數值 FAIL/STOP 不變；K0/F1 合成結果不代表可部署、速度、跨槽 DMTP 或真模型驗收。兩個候選未組合驗證。本包只記錄通過的合成試驗；歷史數值失敗如上列，不丟失。

## Reproduce
1. 在兩個全新隔離 worktree 從共同 base checkout，分別套用 K0.patch 與 F1.patch（`git apply --check` 再 apply）。
2. 分別從補丁提供的 docs/research 目錄編譯 fixture（Apple clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal，include engine/include 及 engine/src/nemochonk/pack/metal）。K0 width/canonical/DSA 由對應 source 三個獨立檔；F1 multi_fixture.mm。未授權不得執行 GPU，真模型與正式服務不參與。
3. Fixtures CLI 使用對應 shader source（engine/src/nemochonk/pack/metal/nc_kernels.metal）及 result.json 的精確 shader SHA：K0 width `--run-k0-width-fixture`；canonical `--run-canonical-only`；DSA `--run-k0-dsa-fixture`；F1 `--run-q8-multi-f1-only`。全部限制明確 isolated no-model scope。
4. `python3 verify.py` 讀原始收據／SHA/marker、安全樣本；`shasum -a 256 -c SHA256SUMS` 驗包。不會啟動模型或 GPU。
