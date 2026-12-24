# Review P0：共同漏寫的假 PASS
原 fixture (33c95f7) 的 0xA7A7A7A7 active sentinel 是有限而非零；若 A/B 同一元素都沒寫，memcmp/finite/nonzero 可錯誤通過。修正不動引擎或 shader： routed/shared active slice 分別經同一個獨立 host validator 認證，逐 32-bit word 必須不是 sentinel、finite、整段 nonzero 且 A/B 完全一致。外側 guard 保持原 A7 bytes。
CPU negative control 實際證明 sentinel finite、nonzero、兩輸出 memcmp 相同，修正後拒絕；另拒一臂漏寫、NaN、signed-zero 差異。2 positives +4 negatives PASS，原始輸出 output-contract-p0.txt。
唯一新 host fixture link rc0，無 GPU。舊 fixture SHA f92788b1c4fdc77cea91afc7f906260da895b047dc35514ab4c2f80b71586213 **拒用**；新實際 binary SHA d9cb16b50804ee51bc759cb9e996b2b624f3aab710d1e63e47860f809f099ede。原 MSL SHA b5a33aca... unchanged. 新 runner 另有fresh review/approval pin；不可使用舊runner/approval，也未宣稱 native MSL PASS.
