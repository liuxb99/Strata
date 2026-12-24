"""Audit deterministic byte reconstruction with no edited numeric values."""
from pathlib import Path
import re,sys,json,hashlib
original,stdout,gpu=map(Path,sys.argv[1:])
raw=original.read_bytes(); plain=stdout.read_bytes(); frames=gpu.read_bytes()
pattern=re.compile(rb'RID_GPU rid=(\d+) phase=x0_forward seq=1 pos=8 gpu_start=\d+\.\d{9} gpu_end=\d+\.\d{9} observed=\d+\.\d{9} status=4\r?\n')
matches=list(pattern.finditer(raw))
assert b''.join(m.group() for m in matches)==frames and pattern.sub(b'',raw)==plain
restored=bytearray(); at=0; g=0
for m in matches:
    count=m.start()-len(restored); assert count>=0
    restored+=plain[at:at+count];at+=count
    n=len(m.group());restored+=frames[g:g+n];g+=n
restored+=plain[at:]
assert bytes(restored)==raw and g==len(frames)
print(json.dumps({'original_sha256':hashlib.sha256(raw).hexdigest(),'recombined_sha256':hashlib.sha256(restored).hexdigest(),'bytes_exact':True,'gpu_indivisible_records':len(matches)}))
