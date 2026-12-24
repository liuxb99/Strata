"""Exact source fragments only, no shader editing or compiler invocation."""
from pathlib import Path
import hashlib,re
import sys
if len(sys.argv)!=3: raise SystemExit("usage: extract_subset.py SHADER NEW_MSL")
s=Path(sys.argv[1]).read_text()
def item(start,semicolon=False):
 i=s.index(start);j=s.index('{',i);depth=1;k=j+1
 while depth:
  if s[k]=='{':depth+=1
  if s[k]=='}':depth-=1
  k+=1
 return s[i:k+int(semicolon)]
parts=['#include <metal_stdlib>\nusing namespace metal;',item('inline float nc_f16_2b('),item('inline float nc_sigmoid('),item('inline float nc_relu2('),item('inline float4 nc_fwht128_sg('),item('struct GemvP {',True),item('struct SmallExpGroup {',True),item('template <int NT>\nkernel void nc_gemv_q8_0('),item('kernel void nc_moe_dedup_small_xsv8('),item('kernel void nc_route2_dedup_xsv8('),item('kernel void nc_route2_dedup(')]
parts.extend(re.findall(r'^template \[\[host_name\("nc_gemv_q8_0_[12348]"\)\]\].*;',s,re.M))
assert len(parts)==16
out='\n\n'.join(parts)+'\n'
p=Path(sys.argv[2]);
with p.open('x') as f:f.write(out)
print(hashlib.sha256(p.read_bytes()).hexdigest(),p)
