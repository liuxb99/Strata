# Nano R4 X1：原生 greedy verify row0 之有界離線收據／TDSM 條件接受機率

基準466f949c3a8740b5f4e25a583a03290b61740923。Claude R4 source review `95160cd68f8b2029b5fd613b71a53d0f4f9fb272`, `docs/research/nano-metal-perf-r0/12_R4_DMTP_SAMPLING.zh-TW.md` blob0a4453a221b8df52445afc5e71ce3567291214f7，已核原文。沒有啟用temperature DMTP，沒有變動正式sample_token、取樣RNG或serve行為。

## 核實資料缺口
現有 `NC_SPEC_DEBUG` 離線run_spec列draft IDs、target argmax IDs、m/K和少量中間數值；`NC_SERVE_STATS`服務只有aggregate accepted/drafted。greedy 0.577等實測不是不同temperature的真機接受率：即使同argmax和greedy接受，目標logits分布可能完全不同。CPU雙分布負對照顯示同greedy成功時 T=.7 的 p(d) 可分別為1.0及1/2048≈0.000488281。沒有完整真model verify logits，正式αT仍NOT_VERIFIED。

## 捕獲契約
- 明確opt-in `--x1-capture <NEWFILE>`，**只屬離線 `--prompts`**。須有明確 `--spec-pack`、`--draft-k 1`、`--gen 2..64`，拒serve/slot probe、vision、其它profile/trace/skip/golden/out與不完整參數，且拒缺少可用drafter。原始引擎default行為不改。
- `encode_verify_batch`已為T=k+1產生完整LOGITS rows。既有run_spec_round返回已完成run_cb fence，保留 row0（262144個FP32、1,048,576B）、`IDS[1]` draft、`OUTTOK[0]` greedy、prompt序號/round/position。不新增GPU命令或fence。只擷取語料為操作者明確選定的測試token序列，不記prompt原文。因I/O影響時間，**不能拿此run的速度當正式benchmark**。
- 只寫新檔O_EXCL/O_NOFOLLOW、0600，拒overwrite。每行完整payload及驗索引，最多64 rows≈64MiB，header `NCX1V001`/vocab/cap，ROW1/meta/FP32，最後END1含recorded與seen；錯誤檔不清理亦不可驗收。收據須同時保存binary exit0、捕獲SHA、prompt token file SHA、完整模型/DMTP/Metal SHA、context/kv、draft k及native stdout/同源版本。
- Mac little-endian FP32；CPU分析器按完整header/row/trailer、最多64、有限數值、draft/greedy token範圍、實際row0 argmax重算、同prompt round與前綴位置推進（greedy accept2/reject1）驗證。拒截斷/錯行/錯狀態/NaN。

## 離線計算（exact Metal 語義，不套CUDA）
`x1-analyze CAPTURE [top_k top_p min_p]` 預設0/1/.005。溫度0用 `draft==argmax`；0.3/0.7/1.0 對同一target完整詞表，依分數降序、tie ID升序。top_k>0 cap4096，top_k=0 cap2048；double exp，relative min_p後於保留集合重新正規化top_p；求p̃_T(d)。輸出各prompt與總samples、平均、min/max及nonzero。這是**greedy path條件估計**，有prefix selection bias，不能聲稱真正sampled sequence分布或最終速度。draft為確定性argmax，TDSM不需draft全分布；若後續拒絕取樣（draft也是隨機），必須另得到完整q（proxy以外為0）及精確殘差，不作本輪。

理論TDSM只在相同prefix下每次沿原Metal sampler及原RNG抽一次target。第一顆抽到draft，下一verify row才同prefix；拒絕即不得消費後續錯prefix的RNG或logits，還要既有state rollback。原 verify T=2與plain T=1 kernel可能捨入不同：CPU oracle只能證同logits算法，未證真模型逐token或distribution等效。後續X2/X3照Claude原門檻，不放寬；目前不改或啟用TDSM。

## 真CPU驗收（不是模型）
- Mac clang++ -mcpu=apple-m1 -std=c++20 -O2 -Wall -Wextra -Werror：144個固定uniform／三 shape pattern×四 config×三 temperatures 與production literal採樣逐token全部一致；同greedy acceptance但p分布相差2048倍負對照成立。
- 完整binary wire合成測試PASS（新檔0600且拒覆寫、三有效row），分析可得合成greedy2/3與T=.3/.7/1.0各0.333496094，**非NemoChonk實測**。incomplete、錯argmax、錯offset、非finite全部exit1。
- Native host syntax、完整host link PASS，CLI缺值/serve/k2/--out皆exit1且無輸出檔、不觸模型或GPU。
- binary SHA9239dd464e16524f268235afa8d0505f41a434e0685c3732a6b4938acdebe1bd，官方metallib原SHA3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba，x1-analyze SHA1669428045a23658a06c6d2e016044935180b55bb7960e1f3195bc0b9730fc04，wire-test SHA2d7fcf038a532b0d288df1c1705fac58209b010f0e724453b1f61beb523f9e92。
- 真模型捕獲/估計、TDSM功能、GPU速度一律NOT_VERIFIED，父級安排唯一安全實機測試；不修改現役服務，不下載模型。

重現CPU：
```sh
D=engine/src/nemochonk/pack/metal
clang++ -mcpu=apple-m1 -std=c++20 -O2 -Wall -Wextra -Werror "$D/nc_spec_x1_analyze.cpp" -o /tmp/x1-analyze
/tmp/x1-analyze --selftest
clang++ -mcpu=apple-m1 -std=c++20 -O2 -Wall -Wextra -Werror "$D/test_nc_spec_x1_capture.cpp" -o /tmp/x1-wire
# Operator-controlled fresh isolated dir, then wire fixture only:
/tmp/x1-wire <new-dir>
/tmp/x1-analyze <new-dir>/good.bin
```
完整host建置沿原build_mac.sh、pin既有官方metallib SHA。實機根代理核資源後選用新binary、同真模型與DMTP pack、合法token file，指定原KV格式和context、--x1-capture新檔；未驗不部署、不推主線。
