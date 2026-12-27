# Muse R1 第二輪實機獨立審查 — Scoped ACCEPT
只讀既有 Mac R1 三臂 receipts、原生 log、source，未重跑模型、修改服務或公開 prompt/回答。原生候選 e3c743fe06c9de34fea86d4c639826a61b0f4098cc3055831c9c127f7b21c6c0（實際 post SHA 同）。三臂 manifest/profile/frontend 共9項 SHA 全等 qualify.py pin，實際共同 target、global/SWA Q8_0、CPU mmproj、suffix0，OFF/ON差異只 draft 路線與 K15，four-off 為4槽。native stderr 每臂皆 Apple M5 Max Metal4 52層、init4096/max262144、ring4096，slot1/1/4，dflash0/1/0、配置19.36/22.36/19.68GiB。實際 INFO backend token 未原樣保存（source INFO-only 編譯已驗證，native device log是真 Metal），/metrics receipt kv 欄為 null，故使用 native ready 直接證明 KV。

## Solo DFlash2 OFF→ON
同192 prompt、256 completion、80 reasoning tokens；兩臂 key truth。直接對 stored JSON text、reasoning、tool arrays 比較（不輸出正文），全相等；兩臂 finish length。OFF offered0 accepted0、native decode23.9tok/s，ON offered1522 accepted149=9.790%, native15.9tok/s（-33.47%），實際 wall11.432→16.629s。首engine token0.429/0.441s，native decode 10716.8/16127.5ms。此條件 DFlash實際執行及單一fixture輸出 parity PASS，但速度 FAIL；不得說普遍 bit-perfect 或推薦K15。四路DFlash仍無驗證。

## 四槽與 Vision/tool
four-off 4 slots configured each262144、peak4、57 polls，其中 exactly50 cumulative advance polls（all 4 request IDs same and generated counters strictly increased, qualify.py）；terminal/serve/server.py:3037–3043 只有收到 native BT 才增加 generation counter，非 HTTP 排隊。原 receipt 存 active/decoding/advance cumulative，而非逐項完整ID/counter raw timeline，獨立可確認 harness/source 不可逐poll raw replay。4 truth true，1024 completion /27.132248s=37.740 tok/s end-to-end；均 length。近滿256K仍NV。Vision合成紅/藍分半圖，獨立正/左右順序字串檢查 true，stop、72 completion；真實工程圖OCR、多圖、Vision混合4槽仍NV。工具一個正確 function/schema typed station/value，獨立 JSON驗收，finish tool_calls，無外部真工具執行。非整套 Hermes 五節點。

## Physical ledger
171樣本 pressure1，swapout delta0、Swap4.186279GiB 固定，Free+Inactive54.959229–78.085068GiB，171/171 等式成立；直接 disjoint free+speculative+anon+file+wired+compressed殘差0.74945–0.79054GiB。新版 platform ledger 單一讀數：strict_free+wired+anon+compressed+file_backed+other=128GiB exactly（speculative不可另加進 disjoint sum，已在 residual）；OSAvailable=Free+Inactive+speculative（57.868713GiB），OSUsed+available128GiB exactly，pageable identity delta0，speculative=8.71875MiB，與 supervisor Free+Inactive口徑需標示。H3 verdict READY_NOW、admit true 是容量 gate，admissionStatus NOT_VERIFIED，file-backed/process ownership NOT_VERIFIED，未測 H3。不得當作物理回收或 Zero-copy 成功。

## Rollback
result arms single-off/single-dflash/four-off/rollback，hold null rollback PASS。qualify.py 規定候選 owner、停止後18080釋放，恢復唯一授權 plist，再查8080 model+4槽；事後獨立讀同一 plist d2ce6b60d332ffdcacfefc74fc0a994a7a4a1605cf9d84c6836d0344e2b50c20、其 held backup 同 SHA、Qwen binary 57702e90c23cfec2577370a9f5675f5d7616721571f89dcece3323e536b17e44 完全符合 pin。未新增 live HTTP推理或啟停 service。

## 原件 SHA（不提交含正文原件）
- qualify.py 95b686caa058c4a47ac74112d6a7f74049d6720cd02029269d94e0ecefd27ea3
- dflash-ab e3ca4fdb9d5696e78d4e2f2c9cd67ab19765bfe6f6ab70f3feec3e4da54851e0
- result ea21b677c17fa9cdcbdc4117c597d4b64b24da4e101c19b262e36645032fd7a3
- samples f03eea9b8df752e2aa32846cd8ab62304e0f7e92084f37658a6d0d7ba8d55e66
- four-platform 5984364dcd7a16be3ae528d686a919bc9b5e4d6483e2afc973d354f728067b35
- single-dflash abff828be04c8649d6562417a076babcb712cbdea5f346adb3abeef44d371439
- single-off 547245236e048b42b483d55b688aefb5f963466dfe2de4bee6e100834cca6c47
- poststop d41da6a02c9902d6fabfa5e66a098271d8d6ac498922d082f7e09849ad57e814
- intent d1eb7832d87cd5662faac44db3fede7227934e0bc70c57e0c77eaa006a27f5d5
- native single-off 645e19595d889cf0d2059a60058c482db9cca1731750794622fc10f789e13560
- native single-dflash 81cad320a2425993c3e1754ed3ef27282be627914798869e605b2d5d8a5f5e15
- native four-off cdcd4a789a15f1c9ca370ce7b63181df98728a310cd6322f54e67ae72449cb50

結論：短 fixture上單路 K15DFlash correctness PASS、performance FAIL；四槽 Q8短並行、固定真值、合成Vision/tool格式 technical PASS；不授予正式四槽DFlash、滿載、速度與H3/整體品質認證。按實測另做 K4/7/8、long-context和 per-slot draft實作驗收。