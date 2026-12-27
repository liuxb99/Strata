# Muse Metal L3 — 首次實機驗收獨立複查與 INFO-only 修正重建
2026-12-27；讀既有實測 receipts，不新增推理、模型或 GPU 執行，未讀取提示詞/回答正文。原 program host 8221d03277566b9c8a50ad685f1675f313e55e54b4f96abde71dbaf4e8e816f2。維護 intent pin 與 profile 實際相符，profile 9bab8e40379bc53a33963c6e822fb6a76d11c806a8ba60b0fa755b4564fb76b6；manifest 0c3c07311fb2652d0a19660282a26f7b3ad55d52ee3c6fca2b81483d8421cb87。實際 profile 為 Muse-Glimmer-1.5-30B-Unbound Q4_K_M，4路，262144，global及SWA q8_0，CPU mmproj 路徑，有 projector 但無圖片測試，--suffix0，沒有 --draft。GLIMMER_IQ_REPACK=0（isolated supervisor）。模型 copy complete 三份 SHA 原證據，internal copy/SSD 外部原件相同尺寸但 inode distinct，本次不重讀 25GB。

## 實際首輪 scope（原 supervisor 設計）
- 官方 GPU synthetic 25 quant+5 mixed SwiGLU+selector+noncausal attention=32項 PASS、0 FAIL。實際 log25b6db7ed71554c474c18bbb007415ef895c6d53f3c64941a7ef730b277e21f7。上游 quant 實測 Q4_K / Q6_K / Q8_0 對應測試通過；不代表整模型數值 parity 已驗。
- READY Apple M5 Max Metal4；52層，KV global q8_0 init4096/max262144、SWA q8_0 ring4096、四槽、chunk512、dflash0 suffix0，Metal配置19.68GiB。startup 4.918299s。native vmmap footprint18.9G（非滿載 256K，勿加上虛擬 411.6G）。4個 n_ctx262144 可用，**未達4個近滿256K**。
- 單路59 completion tokens/2.887668s，finish stop、truth true。四路各176 prompt/256 completion，4 truth true，四槽 active peak4、48重疊 polls，1024 tokens/27.060618s=37.841 tok/s wall end-to-end；四槽均 length finish，第四 slot cached138；未取得實際 native decode overlapping timeline。無品質或公平性普遍認證。
- 原件 result SMOKE_PASS，rollback PASS（原主管腳本已證明 Qwen 恢復），native decode advance、full256K、DFlash、Vision皆 NOT_VERIFIED。

## 128GiB 獨立對帳
80筆 pressure=1、swap 4.186279GiB 無增量，swapout delta0。Free+Inactive 72.68596–93.32019GiB，80/80 完全等於 available_bytes；Free 0.86247–25.88844。READY free2.01263+inactive71.81647=73.82910GiB。物理帳分離：free2.01263、speculative0.02716、anon49.59862、file-backed65.08661、wired4.69521、compressed5.81541，共127.23564，距128 residual0.76436GiB（80筆 residual0.76065–0.76456）。inactive 是 queue category 不可另外加進 disjoint 帳；不可把 Metal 配置與 footprint 疊加。物理檔案快取及映射共享來源尚未逐檔證實，無 zero-copy 物理驗收。READY full256K 所需7.22998GiB 是容量估算，實際 elastic4096。

## INFO-only 重編譯
L5 glimmer_main.cpp SHA a5a92858015a6dae4cf57f6d3a379c2e2dd9a0cd173365ce8cb8f9710c662cbc；原 170860c7271a65fbedcf2080128adede71d12a1ba7994caa95709e161a6cce1f。唯一 diff 是 backend INFO 根據 compile-time STRATA_GLIMMER_METAL/HIP/SYCL 分流，原 hardcode CUDA 改動；訊息 mtp 語義未改（一般 DFlash loaded 不代表四槽 verify 運行）。重編另外3 host unit from c3d6be8；官方 verified embedded header cc2cc7602234fe89745c609f916fec132dd1e4e67d85355bb587430c0463cd35 不變。clang++ build/link0，空 log；arm64、--version 0.1.96，new SHA e3c743fe06c9de34fea86d4c639826a61b0f4098cc3055831c9c127f7b21c6c0。原 held 8221d032… 不變。新 binary 尚未 live INFO，**不得將舊實測冒作新的 complete runtime**。

## 原實測 receipt hashes（僅 SHA；不提交含正文的原件）
isolated-result e395b91a1f6519afffb79a70867454a753f0cb7d63e98a2291b294350b252fc5
candidate-ready 0a857dddad98a4fe354c998e5d8b4b5e7098d9c9652e25a4458b9b24c92d1ed6
poststop 63d9c863535a1aed03f681fd9843e1fe0370285e3b11b140cf6edc64143df7b5
maintenance-intent a95c96e12ec8638986f0e8e3388879f34687816bcca4c48dbe721a511edf0e71
samples24b413681e01fc363de1d78fbd6150b7b96bbad64c3e3aa774b414cfa3fa50ec
vmmap58a3698dd1f9bbd7226c5e81d3551418873fcc8c3caa5b8f16d827e1ecc23458
metal synthetic25b6db7ed71554c474c18bbb007415ef895c6d53f3c64941a7ef730b277e21f7
four-short d50f8e34527b8f730d101e4df71b841664aba9407c97b29bb4ce191aeb0408af
single-smoke be3150ebb753d310e7447850593209e961df2e9807dea6e0782f7c67c2dbb688
