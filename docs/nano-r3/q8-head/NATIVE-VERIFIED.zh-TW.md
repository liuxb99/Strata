# 真四槽 Q8 LM head 隔離原生驗收（2026-12-24）
基準 f32a0c8、實驗源碼656145b23；此分支保留 default-off，僅 --slot-probe 4 --slot-cohort-q8-head --no-spec。不是 HTTP 服務、DMTP、完整 trunk 共享或正式部署。測試同 binary 394cc7a5b32e97720686a1c6be72a8d55266f0a951af1606889350d2c939a216，官方 metallib 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba；唯讀共享原模型、NC_REPACK=0、NC_TMAX=256、ctx4096、Q4_0 KV、4 slots、85GiB cap。短 synthetic token prompts 長8/12/16/20，非長文或真實業務品質測試。Slot probe 不使用 DMTP。

## 修正 fixture 誤判（保留先前失敗事實）
首次獨立 fixture GPU 執行 exit1，原 NT1 對 CPU dyadic oracle 失敗，兩組模型 A/B 未執行。根因：原 fixture 中 (int(j%13)-6)*(i+1)+int(i*3) 的 i 是 unsigned，負 activation 經整數提升包回 uint32，例應 -0.375 卻為 +268435456。此值破壞 promised dyadic exactness，CPU scalar 與 GPU lane reduction 順序可能不同。未改 kernel、權重編碼、閥值或跳過 oracle。新 fixture 明確 signed numerator、每 activation 有界且精確、raw Q8_0 f16/char block decode、獨立整數累積與 scalar cross-check；CPU proof 原組合順序 3/128 差異、修正128/128 exact，僅 CPU 模擬，不當 Metal 實測。原失敗證據隔離保留，未把失敗程式/二進位推送。成功 fixture 投影 full logits bitwise CPU/NT1，第一差異會報 slot/row/value/raw bits。新 host binary SHA6ca3217e6bc72d97de3afe88b4454ab3aea7047f43c9e9d268ccb736c5d08d56。

## 結果
- Native corrected fixture RC0，60/60 N2..4 distinct-buffer gather/project/scatter，輸出逐位元、owner/guard/cancel/duplicate PASS；unknown fence 是 CPU contract，不是 GPU fault injection。
- A16/B16 RC0，60 model decode row receipts，position/lease/token/full logits SHA256/active KV/indexer/GDP/last route scratch 全零差異；4x16 tokens 含 prefill 共64 exact。非逐層 MoE route trace。
- A32/B32 RC0，128 tokens 全 exact。4x31 decode tokens / max slot-window：97.49→112.88 tok/s (+15.8%)；1271.893→1098.506 ms；max gap68.893→38.472 ms。單組 short isolated timing，未驗跨 seed/256K/HTTP/DMTP，不能宣稱服務總速或231–254 tok/s。B stage head GPU 與 gather/scatter 和 wall 分開；B SLOT_TIMELINE GPU 是 argmax-only，不能與 A forward GPU 直接比較。實際結果見 evidence/results-summary.json。
- Fixture/diagnostic/timing全正常退出；warm admission 只在既有 main mapping mincore 全頁報 resident、真實 free/normal pressure/無 swapout 增量、原有 cap 的單維護窗進行，非保證 file-backed 永遠可用。原8080正常恢復（4x256K Q4_0）；未改正式架構。

## 重現
先遵從既有資源/服務維護審批與護欄，不要在正式服務同時載入模型。用相同官方 metallib，在本機單獨 compile fixture/fixture.mm (-std=c++17 -fobjc-arc -O2 -framework Foundation -framework Metal) 並 --run-metal PINNED_LIB。緊接同 binary 二次隔離 model probe；A16/B16 帶 --slot-cohort-receipts，B 另 --slot-cohort-q8-head；A32/B32 無診斷收據。stdout/stderr 分離，必須檢查 rc0。用已收錄 compare-engine-cohort.py、verify-cohort-tokens.py 重算。此 evidence 保存原 benchmark stdout/stderr bytes（核查無私有路徑/憑證/模型文件名）；不包含正式服務原始私有日誌、config、權重或 executable。
