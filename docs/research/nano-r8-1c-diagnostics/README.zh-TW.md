# R8.1b 已驗證的隔離 kernel 診斷（pre-K0）
原始候選 NT8 為 718d6f9，研究計畫 072b99e9。此提交僅保存兩項已獨立審查的 native 微型測試，未修改引擎。不是正式 K0、E1/E2/E3 或 C0–C7 通過，沒有整模型速度數據。
* Canonical：32 routed +16 route 實際 GPU cases，全位元一致。W2 grouped 算術 45260 diff→0，W1 既已相同。獨立 shader patch 可套到原候選 c55db355 的同一檔案，重建精確 shader SHA c52d0aca6c3b459ddc39fcaa85cd57c3fa54943068defe8b28ad4f0969223aa0。此 patch 只作 fixture 重放，不改 host，不當正式 K0。歷史 README 記錄的是當時舊停止線；現行新門檻見 072b99e9。
* Indirect grid：獨立合成 GPU 41/41，27,216,128 個32-bit字逐一 exact，CPU 契約 4320 cases。沒有測真模型 expert U 或 GPU 省時量。兩者皆無整模型、現役服務未中斷、pressure1、Swapout 零增量。
