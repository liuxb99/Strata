#!/usr/bin/env python3
"""Read GGUF header/tensor descriptors only; never read tensor payload."""
import sys,struct,hashlib,json,re
from pathlib import Path
if not __debug__:raise RuntimeError("Do not use python -O")
LIMIT=64<<20
def read_manifest(path):
    with Path(path).open("rb") as f:
        def take(n):
            assert 0<=n<=LIMIT-f.tell()
            b=f.read(n);assert len(b)==n
            return b
        def skip(n):
            assert 0<=n<=LIMIT-f.tell()
            f.seek(n,1)
        def u32():return struct.unpack("<I",take(4))[0]
        def u64():return struct.unpack("<Q",take(8))[0]
        def st(keep=True):
            n=u64();assert n<=LIMIT
            if keep:return take(n).decode("utf-8")
            skip(n)
        sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        def val(t,keep=False):
            if t==8:return st(keep)
            if t==9:
                assert not keep
                et=u32();n=u64();assert n<=10_000_000
                if et in sizes:skip(n*sizes[et])
                else:
                    assert et==8
                    for _ in range(n):st(False)
                return None
            assert t in sizes
            if keep:return int.from_bytes(take(sizes[t]),"little")
            skip(sizes[t])
        assert take(4)==b"GGUF";version=u32();assert version==3
        nt,nm=u64(),u64();assert nt<=100000 and nm<=100000
        meta={}
        for _ in range(nm):
            k=st();t=u32()
            keep=k in ("general.architecture","general.file_type") or k.endswith(".block_count") or k.endswith(".expert_count") or k.endswith(".expert_used_count")
            v=val(t,keep)
            if keep:meta[k]=v
        found={}
        for _ in range(nt):
            name=st();n=u32();assert 1<=n<=4
            dims=[u64() for _ in range(n)]
            ty=u32();off=u64()
            m=re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight",name)
            if m:
                lid=int(m[1]);kind=m[2];assert kind not in found.setdefault(lid,{})
                found[lid][kind]={"name":name,"dims":dims,"ggml_type":ty,"offset":off}
        end=f.tell();assert end<=LIMIT
        f.seek(0);h=hashlib.sha256(take(end)).hexdigest()
    rows=[]
    for m,(lid,v) in enumerate(sorted(found.items())):
        assert set(v)=={"up","down"};a,b=v["up"],v["down"]
        assert a["dims"] in ([768,4096,512],[768,4096,512,1]) and b["dims"] in ([4096,768,512],[4096,768,512,1])
        c={18:36,21:37}
        rows.append({"mslot":m,"lid":lid,"code1":c[a["ggml_type"]],"code2":c[b["ggml_type"]],"up":a,"down":b})
    assert len(rows)==28
    return {"scope":"read-only GGUF descriptors, no tensor payload","version":version,"tensor_count":nt,"metadata_count":nm,"header_bytes":end,"header_sha256":h,"file_size":Path(path).stat().st_size,"metadata":meta,"layers":rows}
if __name__=="__main__":
    assert len(sys.argv)==2
    print(json.dumps(read_manifest(sys.argv[1]),indent=2))
