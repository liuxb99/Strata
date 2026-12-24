# Nano Metal Q4_0 DSA K/V 候選（研究，預設 FP16）
基準 a113f4a70625ccef9f81fd5c21f26d1325167ded。上游同架構 CUDA c09449a6aa6e2f2f41a28ef77e7ce58dc6f16725 提供Q4_0 block32/18B，signed FP16 scale、split nibbles、nearest-even。Metal原F32 projection先轉FP16再量化；不是CUDA BF16數值逐位元承諾。舊Qwen Q4/FWHT不是此格式的數值實作基準。

- `--kv q4_0` 僅原生GGUF啟用，新PSO用內嵌獨立MSL source（runtime compile，原官方metallib不變），預設`--kv fp16`保留。未知或缺失值拒絕。unsupported .strata拒絕。
- K,V: 512→144 bytes/row，8 DSA層、4×262144；4槽理論減少5.75GiB。Index cache仍FP16 256B/row，GDP與MTP原INT8 ring、Vision不變。兩個forward完整寫/讀分支，split attention只在threadgroup解碼選中tile，沒有全KV FP16副本。
- 每槽K/V buffer分開按實際length clone；admission既有模型、lazy、85GiB cap和Vision reserve不改。INFO及stderr明確顯示格式。
- Host native test clang++ C++20 O2 -Wall -Wextra -Werror：PASS，K/V cos0.996313079/0.996306203、dense/sparse0.996087284/0.996087271（同CUDA fixture門檻0.985，合成而非實際模型）。
- Host build同既有官方 library SHA3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba，exit0，候選binary SHA2b896112c96cf069aee15335eb01cd86af4c31b9c952e3c99ddd629671166673。help exit0；`--kv iq3_xxs`與無值各exit1。
- 獨立Metal fixture source/test binary host link PASS；只有根代理安排GPU測試。不將runtime compiler探針或host compile當真GPU結果。需真fixture逐bytes與dense/sparse quantized reference，再真模型單/4路，2K索引邊界與長256K、DMTP驗證、圖片及多槽隔離、記憶體壓力/Swapout/Metal allocation；沒有完成獨立驗收不得部署。

重現（CPU與host，不執行GPU）：
```sh
D=engine/src/nemochonk/pack/metal
clang++ -std=c++20 -O2 -Wall -Wextra -Werror "$D/test_nc_dsa_q4_host.cpp" -o /tmp/q4-host
/tmp/q4-host
clang++ -std=c++20 -O2 -fobjc-arc -Wno-deprecated-declarations -framework Metal -framework Foundation "$D/test_nc_dsa_q4_metal.mm" -o /tmp/q4-fixture
# /tmp/q4-fixture 只允許根代理安排
# Production engine build using verified official artifact:
# NC_PREBUILT_METALLIB=<artifact> NC_PREBUILT_METALLIB_SHA256=<sha> OUT_DIR=<isolated> OBJ_DIR=<isolated> bash "$D/build_mac.sh"
```
