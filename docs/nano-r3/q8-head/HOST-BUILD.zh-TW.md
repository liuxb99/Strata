# 真實 Engine Q8 head cohort：host-only 凍結收據
基準 f32a0c8185cb9831a12135ede268150acfd88c2f。只隔離候選，未啟 GPU、載模型、服務或推送。
- 套用原補丁 SHA256 30bd6c0575074ce9c2a4517e73ae76d5d454ebaf9e07391df760a47ae836ae6c。
- git apply --check PASS；git -c core.whitespace=cr-at-eol diff --check PASS（維持原 CRLF）。
- engine source SHA adfaeb855b5e9ad6ad7f4bde35c9fc25010cc937b339f890a59720e4ea1f6cc6。
- nice+15 host-only build RC0；官方 metallib 複製，不重建 shader。
- arm64 engine binary SHA 394cc7a5b32e97720686a1c6be72a8d55266f0a951af1606889350d2c939a216。
- official metallib SHA 3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba。
- raw build log SHA 4d5c614b95554f88ebbf97c43fd6213a5ad168cfd5a968df3a4272688266871b。
- standalone fixture Mac host compile RC0 SHA 2d0a428e32790b4a18cb35998dd6110d2c73740551dd6e5453136fb335f1e4b9。
- CPU contract 64 ordered subsets, 11 identity/geometry, 2 terminal fence, 4 live receipt negatives. CPU comparator self-test 6/6 includes missing/duplicate receipt, incorrect hash and initial token.

此為 host compile PASS，不是 GPU/真模型/跨槽速度 PASS。B 只有 head 合批，前向 T1 狀態路徑仍獨立；需實際份量同權重 A/B 診斷比對全 logits SHA、active KV/GDP/last route scratch、全部 token（含初始 prefill token），再獨立不帶診斷收據速度測試。Native fixture cancellation negative 不等於正式 engine HTTP CANCEL；unknown fence 只做 CPU classifier。短 context 不覆蓋 >2048 indexer branch。不得推估或部署未驗候選。
