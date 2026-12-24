#!/usr/bin/env python3
"""Pure static proof of source lineage and K0 width-preserving binding."""
import re,subprocess,hashlib
from pathlib import Path
if not __debug__:raise RuntimeError("no -O")
p=Path("engine/src/nemochonk/pack/metal/nc_kernels.metal")
raw=p.read_bytes()
base=subprocess.check_output(["git","show","ed524f6:"+str(p)])
a=raw.index(b"// R81-F1: same K0 exact-width")
z=raw.index(b"template <int NT>\r\nkernel void nc_multi_gemv6_iq",a)
assert raw[:a]+raw[z:]==base, "original K0 shader changed"
s=raw.decode().replace("\r\n","\n")
generic=s.split("template <int NT, bool XSV=false>\nkernel void nc_multi_gemv6_gguf(",1)[1].split('template [[host_name("nc_multi_gemv6_gguf_1")]]',1)[0]
dedicated=s.split("template <int NT>\nkernel void nc_multi_gemv6_q8_k0(",1)[1].split('template [[host_name("nc_multi_gemv6_q8_k0_1")]]',1)[0]
dedicated=dedicated.replace("    if(p.njobs<1u||p.njobs>6u||p.M!=uint(NT)||tg.y!=0u)return;\n","").replace("    if(jb.code!=NC_Q8_0)return;\n","")
generic=generic.replace("NC_FOR_GGUF_FAST_CODE(jb.code, nc_row_dot2_t<NCC, NT, XSV>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc0, acc1);)","nc_row_dot2_t<NC_Q8_0, NT, true>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc0, acc1);")
generic=generic.replace("NC_FOR_GGUF_FAST_CODE(jb.code, nc_row_dot_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc);)","nc_row_dot_t<NC_Q8_0, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc);")
assert re.sub(r"\s+","",generic)==re.sub(r"\s+","",dedicated),"Q8 helper/epilog changed"
for m in range(1,9):
    assert f'host_name("nc_multi_gemv6_q8_k0_{m}")]] kernel void nc_multi_gemv6_q8_k0<{m}>' in s
host=Path("engine/src/nemochonk/pack/metal/nc_engine.mm").read_text()
assert 'nm=k0_f1_multi_name(M)' in host and 'if(r81_f1_probe&&xsv_nt8&&k0_mask==7u)' in host
assert 'const uint32_t nt = xsv_nt8 ? ((k0_mask&2u)?M:8u)' in host
assert 'strcmp(km,"7")' in host and 'const std::string_view expected=f1?combined:' in host
assert hashlib.sha256(raw).hexdigest() in host
assert 'return (k0==7u&&!k0_exact)?2:0;' in host
print("PASS source: K0 shader original bytes preserved, 8 exact-width symbols, same Q8 helpers/epilog, host mask7/fallback/strict gate")
