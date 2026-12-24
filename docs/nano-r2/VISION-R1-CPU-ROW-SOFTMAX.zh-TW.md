# Vision R1 CPU row-parallel：逐位元無損候選（未做完整模型驗收）
基準466f949c3a8740b5f4e25a583a03290b61740923，獨立於GPU softmax研究，不動現役及官方kernel。

GPU softmax候選真實測量（父級提供）560×700：11.3165→5.68575s、CB20720→13040，cos0.99999998385，但BF16有11970/1609728不同、L2 0.0001797，**非bit-exact**。此CPU候選目標是保留原逐row相同數學，不是把GPU近似稱為無損。

- `NC_PIXTRAL_CPU_SOFTMAX_THREADS=1/2/4`，未設或1走原production literal，2/4走bounded GCD synchronous shards，每shard連續row區域，單row只有一writer，不變std::exp(float)、依原索引順序double累加、float除法，啟動前驗worker rounding mode；無並行跨row reduction、fastmath、GPU新kernel、模型/量化改變。未知值、非法shape、非有限input與total fail closed；即使其它row已寫入，在錯誤時不提交PV。
- GCD最多4個utility shards，無跨request共享狀態、無persistent worker，stack context只存在於同步join。QK/PV原兩次Metal fence保持，取消前後原樣；CPU tile期間未提前釋放score buffer。實際 CPU/Strata競爭及FP環境仍須隔離負載驗收，不以合成證明終端輸出。
- 真實Mac native CPU fixture（C++20 O2 -Wall -Wextra -Werror）189組、20,753,889 float逐bit一致，7種rows、9種N及1/2/4 worker；邊界N=1、31、128、257、1024、1972、2000、5624、12100，含常數、浮點極端、0/負0、underflow、任意輸入；NaN/±Inf、空/非法env及geometry反例PASS。與獨立production literal比較，非同一實作自比。
- CPU微基準128 rows、12回平均ms（不是完整圖像速度）：

|N|1 worker|2|4|
|---:|---:|---:|---:|
|1024|0.345552|0.155465|0.086521|
|2000|0.704833|0.304545|0.158219|
|5624|1.823646|0.809031|0.435792|

- 完整host link PASS SHA a5ad66129668077876c3dafa79736333de2cff42651001984366e74d77c0febc；原官方metallib SHA3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba一致。隔離mmproj-only bench SHA339f776d00050b187d92b9dee1a2cb9cf74840c9af15ecee5a54fcf49b2dc3be；CPU fixture SHAacfaad2b1fae622cce03f7f1fd920d927684a7b3b261dd76c334eac3ca724ca9，原stdout SHA45ec09de356e199e3cde1fa85342a76a8bd81861e5d909b7ad221e3472e64df4。
- 完整Vision、BF16逐byte、圖像品質與實際加速 **NOT_VERIFIED**。父級唯一安排安全窗口：同一bench binary、env=1/2/4、相同mmproj/圖/shape，每次獨立輸出，cmp BF16並檢查projection count/RMS與原生timing；真OCR、圖像回答、取消、Strata負載/pressure/Swapout。新增log cpu_softmax_threads及cpu_parallel_softmax_tiles確認候選確實生效。任一完整BF16差異不列無損，或負載明顯退化均不升主線。
- 原模型、Metal資源gate、官方Kernel不改，rollback unset/1或原binary。不部署，不推未驗成果。

重現：`clang++ -mcpu=apple-m1 -std=c++20 -O2 -Wall -Wextra -Werror engine/src/nemochonk/pack/metal/test_nc_pixtral_cpu_softmax.cpp -o /tmp/cpu-softmax-test`，`/tmp/cpu-softmax-test`（純CPU）。完整host沿existing build_mac.sh + SHA pinned official metallib。
