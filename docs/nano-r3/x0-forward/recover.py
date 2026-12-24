"""Recover complete stderr frames from raw combined log, preserve exact original bytes."""
import argparse,json,re,hashlib
from pathlib import Path
def recover(src,dst,count):
 raw=Path(src).read_bytes()
 pattern=re.compile(rb'RID_GPU rid=(\d+) phase=x0_forward seq=1 pos=8 gpu_start=\d+\.\d{9} gpu_end=\d+\.\d{9} observed=\d+\.\d{9} status=4\r?\n')
 sample=re.compile(rb'^X0_SAMPLE rid=(\d+) t=[1-4] rep=\d+ host_total_ms=\d+\.\d{8} host_commit_wait_ms=\d+\.\d{8}\r?$',re.M)
 matches=list(pattern.finditer(raw)); stdout=pattern.sub(b'',raw); gpu=b''.join(m.group() for m in matches)
 gids=[int(m[1]) for m in matches]; sids=[int(m[1]) for m in sample.finditer(stdout)]
 expected=list(range(17,17+count)); assert sorted(gids)==sorted(sids)==expected
 assert b'RID_GPU ' not in stdout and raw.count(b'RID_GPU ')==count and len(stdout)+len(gpu)==len(raw)
 restored=bytearray(); at=g=0
 for m in matches:
  n=m.start()-len(restored); assert n>=0
  restored+=stdout[at:at+n];at+=n
  n=len(m.group());restored+=gpu[g:g+n];g+=n
 restored+=stdout[at:]; assert bytes(restored)==raw and g==len(gpu)
 Path(dst).write_bytes(stdout+b'\n'+gpu)
 print(json.dumps({'original_sha256':hashlib.sha256(raw).hexdigest(),'paired_receipts':count,'bytes_exact':True}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('dst');p.add_argument('--count',type=int,required=True);a=p.parse_args();recover(a.src,a.dst,a.count)
