# L3：Vision競爭排程 per-RID 有界診斷候選（預設停用）

基準 62ed8d9a563c168354130804dbcaf853738d8527 是已完成兩路真實Vision A/B、但品質/排程未達部署的integration候選。此獨立分支**不改softmax/權重/量化/原有GPU kernels/SDK/GPU優先級/任何同步次序**。延續R2 e3091dec19df7a5cd4ea2713a4d3e22f2f6736fd的 decode CB timing思路，專注Vision CB的真正等待分解。未混任何其他L1/L2/R2候選。

## 診斷用法和計數口徑
Native RID多槽設定 NC_VISION_SCHEDULE_TRACE=1（只有值1啟用，unset/default/其他不啟用）。可與原 NC_RID_GPU_TRACE=1、NC_RID_GPU_TRACE_LIMIT=8192 或 16384 搭配；舊trace保留原cap並在 TEXT_SCHEDULE_END 明確count/limit/omitted。沒有RID的舊單槽協議不產生新追蹤。

每張圖實際request由同一個VisionScheduleTrace涵蓋所有image tiles； linear、attention_qk、attention_pv、attention_fused 四個stage分帳。每CB利用原submit/wait，沒有新增fence：
- CPU encode_begin（linear在MPS descriptor建立前、attention在CB建立前）→commit_begin：此段只含該次CPU command準備。
- CPU commit_begin→commit_return，既有wait_return；GPUStart/End在完成後讀取。
- post_commit_wait、GPU span、queue_lower=max(0,gpu_start−commit_return)、observed_lag=wait_return−gpu_end、wake_after_commit=wait_return−max(gpu_end,commit_return)、gpu_remaining=max(0,gpu_end−max(gpu_start,commit_return))、commit_gpu_overlap。若GPU時戳或CPU同軸不滿足順序，獨立bad_cpu/bad_gpu/bad_axis，不推算跨時鐘等待。status error另計。
- 對同軸有效CB：postcommit wait = queue_lower + gpu_remaining + wake_after_commit。GPU在commit返回之前開始或完成時，不可把該段算兩次。queue_lower僅是commit後GPU排程等待的下界；GPUStart/End為CB span不等於每kernel active。
- 所有CB各stage rolling count/sum/max、24 bucket時間histogram（1/2/4…µs，上界p50/p95/p99是bucket bound不是精確分位；overflow上界取已觀測max）、固定128筆決定性全窗口reservoir明細；樣本順序不是時間序，請按seq排序，沒有模型RNG/提示詞/圖片/答覆內容。未啟用時維持舊 aggregate timing path，不加schedule timestamps。
- per-RID text trace從原completed fences記CB span、相同RID interval union、gap histogram（只含非重疊相鄰段）、CPU觀察lag、bad/out_of_order/overlap、first/last；正常DONE提供實際emitted_tokens及decode_ms、DMTP accepted/drafted、finish。CB可能含恢復/verify等工作，不可CB數當token，也不由CB overlap冒稱kernel並行。Native RID/PID/slot對應既有VISION_EVENT的lease；若要逐token interval另用受控SSE，不能把chunk當token。
- 結果正常/取消/錯誤路徑皆在既有fence後report，busy拒絕report零CB。資料固定大小，不在每CB寫日志；正常請求結束前寫聚合與樣本，所以診斷開啟可能拉長terminal wall。致命進程退出可能無END，記錄不完整不得當PASS。低記憶體allocation失敗只印UNAVAILABLE繼續原路徑；不改安全准入。

## 已有證據與下一輪協議
舊同一mode1 560×700 load0/1/2/3 encoder 5.767/6.044/55.298/80.561s，commit+wait−GPU spans 2.205/1.212/51.116/76.042s；load2/3 text CB時間窗聯集51.187/77.683s，強支持GPU競爭造成小Vision CB提交後等待放大，但既有aggregate無法分queue與wake。兩/三路文字提前結束約3–6s，非完整對照。L3隔離目錄已有 run-long-load.mjs＋audit.mjs，獨立 CPU self-test/語法檢查PASS，尚未實際SSE或模型測試。

受控維護只由root啟動；保留原R1精確binary/profile/safety cap回滾。先相同560×700、相同model/seed/圖SHA、0/1/2/3 text，四槽idle/pressure1、Swapout基線；每流16384 max長固定合成序列，所有文字RID真實decode先於圖，原生encoder_gpu_fence才abort自己的文字，若任何先結束、trace截斷、錯配、排隊/安全異常，保留FAIL而非自動替換RID。0.5s安全監測，停止自己的request後原服務需正常drain。逐負載等同覆蓋才比較CPU/GPU兩模式，trace-off性能另量；精確 embedding/logits與OCR品質不屬本診斷。按PID/RID/native slot/lease關聯，核每stage count等於原aggregate CB count、bad_axis=0才算queue/wake分解、128樣本上限、text emitted/DMTP/cancel/公平與時間窗聯集。若資訊不足或GPU/CPU異常，關診斷、由root原樣回滾R1，不改GPU優先級、不降低記憶體門檻。

## CPU/編譯驗收
CPU fixture PASS：合成clock的postcommit partition、GPU commit內完成、invalid clock/status、10006 CB只留128個無重複樣本、text每RID union/gap/reset、histogram。三個原生ObjC++檔案syntax-only PASS；所有原Metal submit/wait/MPS encode呼叫的次序與內容逐一相同、官方kernel源碼byte exact。未完整link、未跑GPU/模型/HTTP/現役，真正計時和公平性 NOT_VERIFIED。本次不推正式成果。

## CPU與source證據 SHA256

```
cf8e274db52a3ba112fc16d5cd483530527b8aa0c6dea02cc05e9addd0a66945  cpu-fixture-final.log
2773fd671b62e44714e2703b856b11e42b05a05b1ba4643488986e06b5497a20  nc_engine.mm.syntax-final.log
8ef22813a71e54041fed0ac5c64d62c27b40158ad516806c29935410889dc877  nc_pixtral_forward.mm.syntax-final.log
d4957491d4824c71bc90a50cb133e4898443b5d458e6e13a8c2ab7e62435aaca  nc_pixtral_linear.mm.syntax-final.log
54e761abe2d820051c5113e2d70f07b83af06a8c8d53dd796d487e9bdf000aa2  source-sync-audit.log
94024621177c8ae09a48df0fb794b4c05de16a1b3ab815058c872d106b009403  test-schedule-final
```

## 重現命令

```sh
D=engine/src/nemochonk/pack/metal
clang++ -std=c++20 -O2 -Wall -Wextra -Werror "$D/test_nc_vision_schedule_trace.cpp" -o /tmp/test-schedule
/tmp/test-schedule
for f in nc_engine.mm nc_pixtral_forward.mm nc_pixtral_linear.mm; do
  MACOSX_DEPLOYMENT_TARGET=15.0 clang++ -mcpu=apple-m1 -std=c++20 -fobjc-arc \
    -x objective-c++ -fsyntax-only -Wno-deprecated-declarations -Iengine/include \
    -I"$D" -Iengine/third_party/zstd-dec "$D/$f" || exit 1
done
```
