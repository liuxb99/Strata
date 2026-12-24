#!/usr/bin/env python3
"""Recompute actual captured layer route statistics; reject partial/forged-shape receipts."""
import sys,json,re,math,hashlib
if not __debug__: raise RuntimeError("Do not run receipt verifier with python -O")
from pathlib import Path
# Manifest from bounded read-only actual GGUF tensor descriptors, not E3 log.
# c55 GGUF loader assigns mslot in ascending block tensor sequence; .strata
# hardcoded 72-position manifest was an incorrect assumption in old parser.
MANIFEST_SHA="da570938a930738410e2c4296ab0ede142d126057509294cd449fd1d294705b9"
manifest_bytes=Path(__file__).with_name("gguf-route-manifest.json").read_bytes()
assert hashlib.sha256(manifest_bytes).hexdigest()==MANIFEST_SHA
MODEL_LAYERS=json.loads(manifest_bytes)["layers"]
assert len(MODEL_LAYERS)==28 and all(x["mslot"]==i for i,x in enumerate(MODEL_LAYERS))
LIDS=[x["lid"] for x in MODEL_LAYERS]
EXPECTED="c3f8b6d214c1550138fbf6875103fb1686dfdd92fce3fcf25804a3ca4ebeae0b"
ARGMAX="b705c3f618813aa20504d9db72f799f526b04a571e65a8ae41cd104e25d99417"
HIST_ROWS=[('65a39bed004f2371cece1d43a86eaa836400b8a15039bf17e408809e95b69428', '0b45a72029ac934d37f54d9827ca48f9c0cd1c21d6db12a5d2330ab5973d8944'), ('90e5ec54844922aeb9ee67b141fb585734f4e2c55e8cd37be8554174bbaeb68b', '673b5d1b575e79a535578acac50879fa81489260bc8a30e1b1947027a7c34242'), ('041f59f25effec656b83957f00cf207360c8e9818314da2f56a798af252b08d6', '7207b41af354a6a8900f317c2b95d5a43c1f7a933d2aafbcb0b8306a0f7bafc5'), ('52dcd6351fdd4281acf93d8ad10afc0ef99316615d287a39a9f9647b54128bf1', '7c77f7d4292966fd4766136a95e1a8ad5044c510dbf0f6b29097914968dbf657'), ('acd4d9401fddc44d6b5e3b4625c4cb36d5b820ecf4f5c1ec736a219db2ec6b48', 'aba7764da6f0db5fcfef2e7b9c7cb1cc8805705bd26ea0a7f20ed66b33f42cfa'), ('a183701566ccffb259debc6aba1e09f57724f27b42c5991f10f73542feb9ef3f', '35145265280c7143e8fc15b93b3aed25d67ce0a17269e4782ac2024158c5d95e'), ('1cdfe5143f9b8d2d79517174a5aa4bffb2dbdc9c4f6608429d2d40bf09b1bdd7', 'c6ba3c1df35f769a88ab2cc8f222fe0e0cb2db5ea1f7141e541dbce5ffc2238e'), ('03ed06fed36584273eebf19e71c88e7c7091cf3e8426ce755f2384c6b40b9901', '8e4d3aa93ddf88bc864a2480670a0e01365a70903e5a1f278b91b5fe1fddb74c')]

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
        assert all(int(d[k])==MODEL_LAYERS[s][k] for k in ("code1","code2"))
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
        assert U==int(d["U"]) and D==int(d["distinct"]) and U-D==int(d["spill"]) and counts==[int(d[f"count{i}"])for i in range(1,5)]
        mn,mx=float(d["weight_sum_min"]),float(d["weight_sum_max"]);assert math.isfinite(mn) and math.isfinite(mx) and mn<=mx and abs(mn-3.16)<=1e-4 and abs(mx-3.16)<=1e-4
        b=U*12288*sum({36:98,37:110}[int(d[k])]for k in ("code1","code2"))
        empty=(80-U)*352;assert b==int(d["logical_bytes"]) and empty==int(d["empty_tgs"])
        assert re.fullmatch("[0-9a-f]{64}",d["weights_sha256"])
        total_b+=b;total_empty+=empty;rows.append({"mslot":s,"lid":LIDS[s],"U":U,"D":D,"spill":U-D,"weight_sum_min":mn,"weight_sum_max":mx,"hist":counts,"logical_bytes":b,"empty_tgs":empty})
    assert len(seen)==28
    for i,line in enumerate(lines[29:37]):
        assert line.startswith("E3_ROW ");d=kv(line);assert int(d["row"])==i and (d["logits_sha256"],d["argmax_sha256"])==HIST_ROWS[i]
    d=kv(lines[-1]);assert d["layers"]=="28" and d["logits_sha256"]==EXPECTED and d["argmax_sha256"]==ARGMAX and d["exact_instrumented"]=="1" and int(d["logical_bytes"])==total_b and int(d["empty_tgs"])==total_empty and d["timing"]=="NOT_MEASURED" and d["mixed_slots"]=="NOT_VERIFIED"
    return {"scope":"actual same-slot fixed token IDs T8 only if native receipt authenticated externally",
            "manifest_sha256":MANIFEST_SHA,"layers":rows,
            "total_U":sum(x["U"] for x in rows),"total_D":sum(x["D"] for x in rows),
            "total_spill":sum(x["spill"] for x in rows),"total_pairs":28*80,
            "U_min":min(x["U"] for x in rows),"U_max":max(x["U"] for x in rows),
            "U_mean":sum(x["U"] for x in rows)/28,
            "group_occupancy_histogram":[sum(x["hist"][i]for x in rows)for i in range(4)],
            "logical_routed_weight_bytes":total_b,"empty_threadgroups":total_empty,
            "direct_total_threadgroups":28*(80*352+896),
            "indirect_estimated_threadgroups":28*(80*352+896)-total_empty,
            "timing":"NOT_MEASURED","natural_text":"NOT_VERIFIED","cross_slot":"NOT_VERIFIED"}
if __name__=="__main__":
    assert len(sys.argv)==2
    print(json.dumps(verify(sys.argv[1]),indent=2))
