# 原生對齊尺寸勘誤（不變更 8d5e9bd 已凍結代碼）
第一輪和第二輪 code4217.png 的原圖標註800×450，實際 Metal 對齊812×476，patch grid 58×34=1972，merged493，embeds509，prompt positions534。第一次實測10.850s。歷史異常原圖560×700為N2000（merged500，embeds524），114.293s，兩者都ceil(N/128)=16因此命令數同20720，但不是完全相同尺寸或輸入，亦非相同負載。FIRST報告將前者N誤寫2000；以原生 projection log為準。不據此計算同圖效能提升。
第二張shapes.png原生對齊644×420，merged345，embeds359，N=1380。
