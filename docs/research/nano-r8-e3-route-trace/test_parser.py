#!/usr/bin/env python3
"""Synthetic parser tests only; never a route/model receipt."""
from pathlib import Path
from tempfile import TemporaryDirectory
from verify_e3 import verify,LIDS,EXPECTED,ARGMAX,HIST_ROWS,MODEL_LAYERS
def synthetic():
    lines=["E3_META scope=same_slot_only t=8 pos0=8 layers=28 trace_bytes=72128 device_before=1000000 device_after=1081920 timing=NOT_MEASURED"]
    total_b=total_empty=0
    for m,lid in enumerate(LIDS):
        idx=[q%10 if m%2==0 else q for q in range(80)]
        g=[];last={}
        for q,e in enumerate(idx):
            if e not in last or len(g[last[e]][1])==4:last[e]=len(g);g.append((e,[q]))
            else:g[last[e]][1].append(q)
        u=len(g);d=len(last);cnt=[sum(len(q)==i for _,q in g)for i in range(1,5)]
        c1,c2=MODEL_LAYERS[m]["code1"],MODEL_LAYERS[m]["code2"];b=u*12288*sum({36:98,37:110}[c]for c in (c1,c2));empty=(80-u)*352;total_b+=b;total_empty+=empty
        lines.append(f"E3_LAYER lid={lid} mslot={m} code1={c1} code2={c2} distinct={d} U={u} spill={u-d} weight_sum_min=3.16 weight_sum_max=3.16 "+ " ".join(f"count{i+1}={cnt[i]}" for i in range(4))+f" logical_bytes={b} empty_tgs={empty} idx="+",".join(map(str,idx))+" group="+";".join(f"{e}:"+",".join(map(str,q)) for e,q in g)+" weights_sha256="+"a"*64)
    lines.extend(f"E3_ROW row={r} logits_sha256={HIST_ROWS[r][0]} argmax_sha256={HIST_ROWS[r][1]}" for r in range(8))
    lines.append(f"E3_COMPLETE layers=28 logits_sha256={EXPECTED} argmax_sha256={ARGMAX} exact_instrumented=1 logical_bytes={total_b} empty_tgs={total_empty} timing=NOT_MEASURED mixed_slots=NOT_VERIFIED")
    return lines
with TemporaryDirectory() as d:
    p=Path(d)/"SYNTHETIC_ONLY.log"
    records=synthetic()
    p.write_text("\n".join(records)+"\n");r=verify(p)
    assert len(r["layers"])==28 and r["empty_threadgroups"]==14*60*352
    cases=[records[:-1],records[:2]+records[3:],records[:2]+[records[1]]+records[3:],
           [records[0].replace("trace_bytes=72128","trace_bytes=72129")]+records[1:],
           records[:1]+[records[1].replace("U=20","U=21")]+records[2:],
           records[:1]+[records[1].replace("0:0,10,20,30","0:0,0,20,30")]+records[2:],
           records[:-1]+[records[-1].replace("exact_instrumented=1","exact_instrumented=0")],
           records[:-1]+[records[-1].replace("mixed_slots=NOT_VERIFIED","mixed_slots=PASS")],
           records[:-1]+[records[-1].replace(EXPECTED,"d"*64)],
           records[:1]+[records[1].replace("weight_sum_min=3.16","weight_sum_min=3.1")]+records[2:],
           records[:1]+[records[1].replace("spill=10","spill=11")]+records[2:],
           records[:29]+[records[29].replace(HIST_ROWS[0][0],"d"*64)]+records[30:],
           records[:1]+[records[1].replace("lid=3 ","lid=5 ")]+records[2:],
           records[:1]+[records[1].replace("code1=37","code1=36")]+records[2:]]
    for i,c in enumerate(cases):
        assert c!=records
        p.write_text("\n".join(c)+"\n")
        try:verify(p)
        except (AssertionError,KeyError,ValueError):continue
        raise AssertionError(f"accepted negative {i}")
    print(f"PASS SYNTHETIC parser 1 positive/{len(cases)} negatives; no actual model U measured")
