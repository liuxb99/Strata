"""Build-time only: embed exact research kernel + local helpers, no runtime FS/network."""
import hashlib
import pathlib
import sys

src=pathlib.Path(__file__).resolve().parent.parent/'shaders/glimmer_quant.metal'
s=src.read_text()
def between(a,b):
    if s.count(a)!=1: raise ValueError(a)
    i=s.index(a)
    return s[i:s.index(b,i)]
parts=[
    '#include <metal_stdlib>\nusing namespace metal;\n',
    between('static inline float rd_f16_2b(', 'static inline float e8m0_to_f32_half('),
    between('static inline void decode_k4_sc_mn(', '// Function constants'),
    between('struct MatArgs {','kernel void k_gemv_quant('),
    between('// Research-only raw Q4_K multi-row verifier.', '// ---- Kernel 2:'),
]
kernel='\n'.join(parts)
if 'DeviceIqTables' in kernel or '#include "' in kernel or ')Q4KSRC"' in kernel:
    raise ValueError('unexpected dependency')
header='// Generated from exact local source only.\n#pragma once\nstatic constexpr const char* kQ4KVerifyMSL = R"Q4KSRC(\n'+kernel+')Q4KSRC";\n'
out=pathlib.Path(sys.argv[1])
if out.exists(): raise FileExistsError(out)
out.write_text(header)
print('minimal MSL SHA256',hashlib.sha256(kernel.encode()).hexdigest())
