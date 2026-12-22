# R3：Mac Studio 記憶體實機調研暨 G3／G4 規劃

- 中文報告：[REPORT.zh-TW.md](REPORT.zh-TW.md)
- English report: [REPORT.en.md](REPORT.en.md)
- 01 實機帳本與程序盤點／02 macOS 隱藏限額與 Metal／03 閒置程序安全退出／04 原始碼審查／05 G3／G4 實作規格
- `tools/`：只讀診斷工具（不送訊號、不 sudo、不 purge、不寫 sysctl）

審查基準：h3-speed-project `research/mmh3-pose-r3-integration@5f44ca32691e38b19417d308c20d3adf2bdddff7`；AI-Movies-go `rd/director2-mac-video-admission-contract@2f094356`；Strata `research/strata-tela-shared-gpu-r2@40f0f34`。
