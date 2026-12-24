#!/usr/bin/env python3
"""Recompute actual captured layer route statistics; reject partial/forged-shape receipts."""
import sys,json,re
from pathlib import Path
LIDS=[5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66]
EXPECTED="c3f8b6d214c1550138fbf6875103fb1686dfdd92fce3fcf25804a3ca4ebeae0b"
ARGMAX="b705c3f618813aa20504d9db72f799f526b04a571e65a8ae41cd104e25d99417"
def kv(line):
    fields=line.split()[1:]
    d=dict(x.split("=",1)for x in fields)
    assert len(d)==len(fields)
    return d
def verify(path):
    lines=[l for l in Path(path).read_text().splitlines() if l.startswith("E3_")]
    assert len(lines)==38 # META,28 layers,8 rows,COMPLETE
    assert lines[0].startswith("E3_META ") and lines[-1].startswith("E3_COMPLETE ")
    meta=kv(lines[0]);assert meta["scope"]=="same_slot_only" and meta["t"]=="8" and meta["pos0"]=="8" and meta["layers"]=="28" and meta["trace_bytes"]=="72128" and meta["timing"]=="NOT_MEASURED"
    before,after=int(meta["device_before"]),int(meta["device_after"]);assert 0<=after-before<=1<<20 and after<=85<<30
    seen=set();total_b=total_empty=0;rows=[]
    for line in lines[1:29]:
        assert line.startswith("E3_LAYER ")
        d=kv(line);s=int(d["mslot"]);assert 0<=s<28 and s not in seen and int(d["lid"])==LIDS[s];seen.add(s)
        idx=list(map(int,d["idx"].split(",")));assert len(idx)==80 and all(0<=e<512 for e in idx)
        assert all(len(set(idx[j:j+10]))==10 for j in range(0,80,10))
        g=[];latest={}
        for q,e in enumerate(idx):
            if e not in latest or len(g[latest[e]][1])==4:
                latest[e]=len(g);g.append((e,[q]))
            else:g[latest[e]][1].append(q)
        actual=[]
        for entry in d["group"].split(";"):
            e,q=entry.split(":");actual.append((int(e),list(map(int,q.split(",")))))
        assert g==actual
        U=len(g);D=len(latest);counts=[sum(len(q)==n for e,q in g) for n in range(1,5)]
        assert U==int(d["U"]) and D==int(d["distinct"]) and counts==[int(d[f"count{i}"])for i in range(1,5)]
        b=U*12288*sum({36:98,37:110}[int(d[k])]for k in ("code1","code2"))
        empty=(80-U)*352;assert b==int(d["logical_bytes"]) and empty==int(d["empty_tgs"])
        assert re.fullmatch("[0-9a-f]{64}",d["weights_sha256"])
        total_b+=b;total_empty+=empty;rows.append({"mslot":s,"lid":LIDS[s],"U":U,"D":D,"hist":counts,"logical_bytes":b,"empty_tgs":empty})
    assert len(seen)==28
    for i,line in enumerate(lines[29:37]):
        assert line.startswith("E3_ROW ");d=kv(line);assert int(d["row"])==i and all(re.fullmatch("[0-9a-f]{64}",d[k])for k in ("logits_sha256","argmax_sha256"))
    d=kv(lines[-1]);assert d["layers"]=="28" and d["logits_sha256"]==EXPECTED and d["argmax_sha256"]==ARGMAX and d["exact_instrumented"]=="1" and int(d["logical_bytes"])==total_b and int(d["empty_tgs"])==total_empty and d["timing"]=="NOT_MEASURED" and d["mixed_slots"]=="NOT_VERIFIED"
    return {"scope":"actual same-slot T8 only if native receipt authenticated externally","layers":rows,"logical_routed_weight_bytes":total_b,"empty_threadgroups":total_empty,"timing":"NOT_MEASURED","cross_slot":"NOT_VERIFIED"}
if __name__=="__main__":
    assert len(sys.argv)==2
    print(json.dumps(verify(sys.argv[1]),indent=2))
