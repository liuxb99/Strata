# oMLX 0.8.9 / Muse 1.5 M5 Max 配方研究（純資料）

官方 stable v0.8.9，source signed tag 7053ba8ec993290e17856c317e184a20a4a016f7：https://github.com/jundot/omlx/releases/tag/v0.8.9 。macOS 26/27 bundled DMG 405651272 bytes，SHA256 a8d48a76ebf0253cea0bbca61ebe8d3c39af0c19877b63ffca7676080a6264f9，官方公開 GitHub release API metadata；未下載／驗證 binary 本體。使用前查實際 hash、codesign、M5 native kernels，僅固定版本隔離，不自動啟動 GUI 或修改 Hermes。

## 原始同機公開數據（非本機）
https://omlx.ai/benchmarks/performance/4vh9yjzx：M5 Max 40c/128GB、oMLX0.8.9、macOS27.3.1、195K實際上下文/200K設定，PP594.5、TG67.3、TTFT336.408s、active21.92GB、footprint23.98GB，DFlash adaptive、draft quant off、A8 off、activation_fp16 off、turboquant KV off、temperature1/top_p.95/top_k64、thinking on。標題 target Muse-Glimmer-1.5-30B-INT4-MLX，draft Muse-Glimmer-1.5-30B-INT4-assistant-MLX；公開 recipe 未標明 owner/revision，同名repo存在多個，無法判定實際 owner。不是四路滿256K證據。
https://github.com/jundot/omlx/pull/6913：M5 Max sampled code 4請求舊版本128→190 tok/s，1路118→120，code edit209→246；數值依公開配方/model/負載而異，不轉作本機期待保證。

## 可靠目標（固定 HF 版本與來源）
選 Avifenesh 的 QAD/QAT 原始碼量化布局轉換，不選未驗證 oQ4e 或 modified/abliterated 變體，不重新量化。兩個模型均 Apache-2.0、Meta 使用政策不變。
- https://huggingface.co/Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX/tree/8eda84afe2a68aeae0ae86eb9de95b2ad214fae2 （17,376,241,488 B safetensors）。
- https://huggingface.co/Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX/tree/e465e84f6547b61474479044ff1663f606a4d18b （1,870,223,992 B safetensors）。
總 weights 19,246,465,480 B（不含 tokenizer/config）。檔案 hash 皆 HF 公開 API declared digest，並非本機檔案 hash。見 HASHES.tsv；實際下載後須逐件核對。原始 Meta INT4 target a40eef960bfbb0afd41ced4ba1fc168f46d968bf，assistant1966a87abdb368b106ae19d1382667ecf6d0b928；兩份 myron-import.json 直接聲明來源、檔案hash與驗證證據。原始4-bit code 保留，但 scale/bias BF16 refit，因此不宣稱全部權重逐位元無差。Model card 公開 32,704 held-out positions vs BF16：Meta INT4 KL.0559/top92.30%/PPL4.137；此MLX KL.0561/top92.22%/PPL4.138。作者驗證非本機。Vision layout卡、橫縱圖片已測，video未測。對比另同名 Linroex target 7819f09fa6ae655571095d70357181fdfd4b7e22, assistant449d0be887c3d5dafd790b2e9e31342e642eb12b，是不同 blobs，勿重複下載或混搭。

## 原生設定範圍
官方 source 7053ba8，CLI blob028577cb08e865449603c14e897e4a6fef786a5b：serve --base-path <fresh SSD5 base> --model-dir <SSD5 models> --host 127.0.0.1 --port 8081 --max-concurrent-requests 4 --memory-guard safe --headless。初始冷測 --no-cache（內部 KV 仍存在）；隔離 SSD cache 後續另測。不得公開 token-free API；正式8081服務配置需實際授權；不改8080或同時載兩套大型模型。
model_settings.json schema version4（model_settings.py bf08fd4bcee392c246d8a5457bcecf585220a4ce）；version<4 migration會移除 false draft_quant 及 mode 等UI舊值。models map key須使用實際 model discovery ID。參考 RECIPE.json（佔位路徑須換為實際已核對隔離絕對目錄，不是可直接啟動配置）。
server.py 7f649e61155d27e74a3dd4528a60174c7cf9de49：設定的 max_context_window explicit override優先，model max position1,048,576。scheduler.py ed0774e9b0e036d91db5f2c16d3cce9d855e19b3：max_num_seqs admission cap可因序列模型、overflow recovery或memory requeue降為1，不等於4槽常駐，須實測重疊。原 target config 52 layers,2 KV heads,head_dim128,SWA2048; 官方 #6662確認13global/39local，4×262144 BF16 payload理論約13.305GiB（不含draft、cache、workspace、weights、padding），非實際alloc。

## DFlash 與 A8 限制
https://github.com/jundot/omlx/pull/6662：來源實作 per-row trims/rollback，原多請求降為 plain 現可實際共享verify。sampled 長64K BF16 KV例子仍可能收益負（8.5→8.1），adaptive策略停泊draft；CPU seed sweep曾有2近似不一致，batched images未測。公開 #6913 共享 row budget不等於所有工作負載加速。
https://github.com/jundot/omlx/pull/6672：同 M5 Max G64的A8 prefill 2K1036→1475，8K754→1159，16K656→890，32K544→740 tok/s，DFlash OFF，A16作精度基準；teacher-forced math top1 22/24，KL.0139，未上完整 server/A8+DFlash並行。故A8先OFF；未經獨立驗收不可宣稱無損。oMLX model_settings a8_prefill_enabled預設None=off，activation_fp16 false、KV量化false；dflash draft quant 預設會啟用，明確 false 用原已量化權重。

驗收順序：官方 bundle/模型完整性、1路短文/工具/圖像/seeded deterministic對照，DFlash off→on、1/2/4同時請求證據，32/64/128/256K逐級，逐槽獨立truth、首token、總吞吐、尾延遲、接受率、實體記憶體/Swapout、保護服務。A8、affine8 KV獨立單變數驗收，不能把配置值或第三方效能冒稱本機。未執行任何下載、安裝或服務。
