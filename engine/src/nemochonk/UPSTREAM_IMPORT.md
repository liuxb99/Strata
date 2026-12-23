# Upstream NemoChonk Metal engine import

Source: Niko1221/Strata main 112694e6c55b9e6c5e336adc613824d309e39396 (2026-12-23; latest tag v0.2.40 = 715c2c3b). Copied byte-for-byte, no edits, so a later full upstream merge sees identical files.
Version string: build_mac.sh reads engine/CMakeLists.txt here (0.1.77), so this build reports 0.1.77, not upstream 0.1.92.

```
65d9d89a3adfe62c  include/strata/nemochonk/nemochonk_abi.hpp
84dcfa7624c22b8a  include/strata/nemochonk/nemochonk_codecs.hpp
d74de22ca7686e21  include/strata/nemochonk/nemochonk_file.hpp
4fdfec7553436c5c  include/strata/quant/strata-quant-common.h
4a78afc0923f07e9  src/nemochonk/NOTICE.md
529d103ddba72d4b  src/nemochonk/UPSTREAM_IMPORT.md
a45a99ee4fc52bd2  src/nemochonk/pack/metal/build_mac.sh
a3bf6a4142aa3ecb  src/nemochonk/pack/metal/nc_engine.mm
78d70c0bdbd06bd8  src/nemochonk/pack/metal/nc_kernels.metal
3168792119ba669a  src/nemochonk/pack/metal/nemochonk_core.metal
13bb96062098425c  src/nemochonk/pack/metal/nemochonk_dmtp5.metal
d4d250078f469f44  src/nemochonk/pack/metal/nemochonk_dsa_mqa.metal
437e56d1f6d5d8bf  src/nemochonk/pack/metal/nemochonk_gdp.metal
1859cf9a511cc3e4  src/nemochonk/pack/metal/nemochonk_metal_engine.hpp
83514fedc511c6eb  src/nemochonk/pack/metal/nemochonk_metal_main.cpp
9086f960c537cc01  src/nemochonk/pack/metal/nemochonk_moe.metal
0f8fbcabcf4c61f6  src/nemochonk/pack/nemochonk_file.cpp
```
