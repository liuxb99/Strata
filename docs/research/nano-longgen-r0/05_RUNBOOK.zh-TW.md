# 05 實機執行手冊（Hermes／小豆）

所有指令在本分支 `docs/research/nano-longgen-r0/tools/` 下執行。結果摘要推回本分支 `docs/research/nano-longgen-r0/evidence/<編號>/`。repo 是公開的：**不要提交 IP、主機名、金鑰、使用者路徑或私人對話內容**。

## Hermes（UL7）
1. E0-UL7（唯讀，約 1 分鐘）
   ```
   python ul7_probe.py --out %TEMP%\ul7_probe.json
   ```
   Hermes 若跑在 WSL，在 WSL 內執行；Hermes 設定不在 `~/.hermes` 時加 `--hermes-home <路徑>`。端點若要金鑰才能回 `/v1/models`，再加 `--send-config-key`（只送給同一份設定裡的端點）。
   只把 03 E0-UL7 列出的欄位手抄成 `evidence/e0/ul7.json`。
2. 用 E0 找到的同一組設定，重跑一次萬字長歌行（原樣指令），保存原始輸出全文、每次請求的參數與 usage；放 `evidence/e5-ul7/`。

## 小豆（Mac）
前置：建置本分支研究 binary（與現役相同 build 流程，輸出到隔離資料夾，不覆蓋現役檔案）。本分支相對 a8446f2 只多兩個研究選項：`--kv fq8_0`、`NC_GOLDEN_TEACHER_K=256`；未指定時行為與 a8446f2 相同。**雲端無法編譯 Metal，第一次 build 與 `--help`、`--kv fq8_0` 的載入請先確認。**

```sh
export BIN=<研究 build>/strata-nemochonk-metal METALLIB=<現役同一 metallib> \
       MODEL=<現役第一個 GGUF 分片> MXSRC=<現役 pinned MXFP4 MSL> STRATA_KEY=<8080 金鑰，若需要>
T=docs/research/nano-longgen-r0/tools; O=~/r0-out
sh $T/mac_preflight.sh $O/e0                                  # E0-Mac：只讀
python3 $T/gguf_meta.py <兩個分片> --json $O/e0/meta.json   # E0-meta：只讀檔頭
```
E1Q（最重要；參考檔需在可下載的機器取得 `jesdga/basalt-quality-v2` 的 `mistral5-nano-preview/` 資料夾）：
```sh
python3 $T/strata_quality_bridge.py make-inputs ref_mistral5_nano_assistant.safetensors $O/q_in --smoke
QKVS="q4_0 fp16 fq8_0" sh $T/mac_sweep.sh quality $O/q $O/q_in
for k in q4_0 fp16 fq8_0; do python3 $T/strata_quality_bridge.py to-basalt ref_mistral5_nano_assistant.safetensors $O/q/golden_$k $O/q/txt_$k --smoke; done
python3 <basalt>/tools/quality_suite/score.py ref_mistral5_nano_assistant.safetensors --smoke --basalt $O/q/txt_fp16/conv_*.txt --basalt2 $O/q/txt_q4_0/conv_*.txt --json $O/q/smoke_fp16_vs_q4.json
```
smoke 通過後去掉 `--smoke` 跑全套（417 段，最長 34K token）。

E1C／E1L／E2／E6（輸入用 E5 產生的 `*.ids.json`，或 `/tokenize` 取得的 token id）：
```sh
sh $T/mac_sweep.sh golden $O/e1 <含 *.ids.json 的資料夾>
TRACE_N=2112 sh $T/mac_sweep.sh trace $O/e2 <某個 .ids.json>
SPEC_PACK=<現役 DMTP5 .strata> sh $T/mac_sweep.sh dmtp $O/e6 <某個 .ids.json>
```
E5／E9（8080 一般客戶端用法，一次一個請求、至少 2 槽空閒才送；若你判斷當下有人在用就跳過）：
```sh
python3 $T/run_longgen.py --prompts $T/../prompts --configs $T/../configs_r0.json --seeds 1,2,3 --out $O/e5
```
E7（只在四槽全空時開始；最多四個 1024 token 的請求）：
```sh
python3 $T/concurrency_check.py --prompts $T/../prompts --out $O/e7
```
每一步的 `sweep.log` 有 `SKIPPED_MEMORY`／`INVALID` 就原樣回報，不要放寬閘門。
