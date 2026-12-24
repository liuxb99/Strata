from pathlib import Path
import re,hashlib,subprocess
root=Path(__file__).resolve().parents[3]; base=root/'engine/src/nemochonk/pack/metal'
s=(base/'nc_kernels.metal').read_bytes();h=(base/'nc_engine.mm').read_bytes()
old=subprocess.check_output(['git','-C',str(root),'show','c55db355:engine/src/nemochonk/pack/metal/nc_kernels.metal'])
syms=re.findall(rb'host_name\("([a-zA-Z_0-9]+)"\)',s)
prev=re.findall(rb'host_name\("([a-zA-Z_0-9]+)"\)',old)
assert len(syms)==len(set(syms)) and set(prev)<=set(syms)
names=[]
for m in range(1,9):
 for stem in ('nc_gemv_q8_0_','nc_gemv_gguf_k0_','nc_multi_gemv6_gguf_k0_'):
  names.append((stem.replace('_k0_', '_xsv')+'8' if m==8 and '_k0_' in stem else f'{stem}{m}').encode())
 for suf,code in [('iq3xxs',36),('iq3s',37)]:
  for tag,canonical in [('',False),('_canonical',True)]:
   name=f'nc_moe_fused_dedup_k0_{m}{tag}_{suf}'
   names.append(name.encode())
   assert f'host_name("{name}")]] kernel void nc_moe_fused_dedup_c<{code}, true, {str(canonical).lower()}, {m}>'.encode() in s
table=h[h.index(b'static const char* k0_q8_name'):h.index(b'void gemv(const Tensor& w,')]
for name in names:assert syms.count(name)==1 and table.count(b'"'+name+b'"')==1,name
assert hashlib.sha256(s).hexdigest().encode() in h
for m in range(1,9):assert (m*32*16)*256*4<=64*8*16*256*4
assert b'eng.xsv_nt8=false;eng.k0_mask=0;eng.run(8,0,0,0,false);' in h
assert b'eng.xsv_nt8=candidate;eng.k0_mask=k0;' in h
assert b'return (k0==7u&&!k0_exact)?2:0;' in h
print('SOURCE_CONTRACT PASS symbols',len(syms),'baseline retained',len(prev),'added',len(set(syms)-set(prev)),'host literal names',len(names),'max PACC target records',8*32*16,'allocated',64*8*16)
print('scope: static source names/guards only; CPU host build, MSL compile, native numeric/throughput/state NOT_VERIFIED')
