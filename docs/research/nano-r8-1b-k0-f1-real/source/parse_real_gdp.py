#!/usr/bin/env python3
"""Strict offline parser for forthcoming F1 actual selected-GDP receipt, never run GPU."""
import json,sys,math,re,statistics
from pathlib import Path
if not __debug__:raise RuntimeError("Do not use -O")
EXPECTED_WEIGHTS={
"blk.0.attn_q.weight":(10027008,0,"0f955fb47c46b518bab9af85f47e4c096d24ca999751742726abbdd6a79fa55a"),
"blk.0.attn_k.weight":(30081024,128,"ea436150c57e74ac323fad57f387874c1e49db8080f271538689478207780853"),
"blk.0.attn_v.weight":(15040512,64,"08575af7da318a03f1e09bea2510f36a6d2740661925836593e40767d55382e6"),
"blk.0.attn_gate.weight":(5013504,0,"8352353c1e2f538e1b561c67a4b33f536ec172faa0cc244a6c360144a0f162de"),
"blk.0.ssm_alpha.weight":(78336,0,"72d3e35a0e59326b64830142e9931e617d3be9a6fa5788d2f94d75ab0081e3e4"),
"blk.0.ssm_beta.weight":(235008,1,"847096cbe31958107a8ad3e0f96258a9ad8732974ce77165371fc1934594eb70")}
# Historical E1 actual generic XSV8 sampled FP64 oracle, first/last exact.
HIST_ORACLES={1: (1.0617077350616455e-07, 1.174059039030073e-07, 1.1045409012585878, 1.1045409440994263), 2: (1.5459954738616943e-07, 1.0189939215071552e-07, 1.9924347046762705, 1.9924348592758179), 3: (1.5832483768463135e-07, 9.448689454012586e-08, 1.9924347046762705, 1.9924348592758179), 4: (2.1979212760925293e-07, 9.776566415713649e-08, 1.9924347046762705, 1.9924348592758179), 5: (2.1979212760925293e-07, 9.476542320309054e-08, 1.9924347046762705, 1.9924348592758179), 6: (2.1979212760925293e-07, 9.351229253598454e-08, 1.9924347046762705, 1.9924348592758179), 7: (2.1979212760925293e-07, 9.120769249155438e-08, 1.9924347046762705, 1.9924348592758179), 8: (2.1979212760925293e-07, 9.127699448185375e-08, 1.9924347046762705, 1.9924348592758179)}
# Extract the exact historical pins from the same immutable fixture source;
# caller validates its source SHA separately. No value learned from new result.
def refrows():
    s=Path(__file__).with_name("real_gdp_bench.mm").read_text()
    chunk=s.split("historicalRows[8][8]={",1)[1].split("};",1)[0]
    h=re.findall(r'"([0-9a-f]{64})"',chunk);assert len(h)==36
    return {(m,r):h[m*(m-1)//2+r]for m in range(1,9)for r in range(m)}
def kv(l):
    fields=l.split()[1:];d=dict(x.split("=",1)for x in fields);assert len(fields)==len(d);return d
def p95(v):
    v=sorted(v);return v[math.ceil(.95*len(v))-1]
def parse(path,rc):
    assert rc=="0"
    lines=[l for l in Path(path).read_text().splitlines()if l.startswith("F1_")]
    assert lines[0].startswith("F1_META ") and lines[-1].startswith("F1_COMPLETE ")
    m=kv(lines[0]);assert m==dict(library_sha256="ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8",symbols="243",actual_weight="1",synthetic_input="1",full_precision_accum="1",scope="selected_GDP_only",exact_width="1",warmup="2",iters="16")
    comp=kv(lines[-1]);assert comp==dict(selected_GDP_only="1",full_model="NOT_RUN",routed_experts="NOT_RUN",exact_same_M="1",weight_unchanged="1",logical_bandwidth_only="1")
    w={};samples={};oracles={};rows={};scope=None;hist=refrows()
    for l in lines[1:-1]:
        d=kv(l)
        if l.startswith("F1_WEIGHT "):
            name=d["name"];assert name not in w;w[name]=(int(d["bytes"]),int(d["permD"]),d["sha256"])
        elif l.startswith("F1_SCOPE "):
            assert scope is None;scope=d
        elif l.startswith("F1_SAMPLE "):
            key=tuple(int(d[x])for x in ("M","on","rep"));assert key not in samples and d["status"]=="4" and d["exact"]=="1"
            lo,hi,g,h,e,c,bw=(float(d[x])for x in ("gpu_start","gpu_end","gpu_ms","host_ms","encode_ms","commit_ms","logical_GBps"))
            assert all(math.isfinite(v) and v>0 for v in (lo,hi,g,h,e,c,bw)) and hi>lo
            assert abs(g-(hi-lo)*1000)<1e-5 and abs(h-e-c)<1e-5 and int(d["logical_bytes"])==60475392 and abs(bw-60.475392/g)<1e-6
            samples[key]=(g,h,e,c,bw)
        elif l.startswith("F1_CPU_ORACLE "):
            key=tuple(int(d[x])for x in ("M","on","rep"));assert key not in oracles and int(d["sample_count"])==key[0]*32 and d["oracle_scope"]=="sampled_rows_only"
            vals=tuple(float(d[x])for x in ("max_abs","relative_l2","max_ref_abs","max_output_abs"));assert all(math.isfinite(v)and v>=0 for v in vals);oracles[key]=vals
        elif l.startswith("F1_ROW "):
            key=tuple(int(d[x])for x in ("M","on","rep","row"));assert key not in rows and d["historical_exact"]=="1" and d["logits_sha256"]==hist[key[0],key[3]]
            rows[key]=d["logits_sha256"]
        else:raise AssertionError(l)
    assert w==EXPECTED_WEIGHTS and scope
    assert scope["case"]=="gdp_layer0_split" and int(scope["weight_bytes"])==int(scope["actual_weight_buffer"])==60475392 and int(scope["x_bytes"])==98304 and int(scope["y_bytes"])==592960
    assert 0<=int(scope["device_after_buffers"])-int(scope["device_before"])<=96*1024*1024 and scope["input_sha256"]=="0508b5804091f7c24bd9f716e414e964aeef2ccda158bdbfd9280009462987ab"
    assert set(samples)=={(m,a,r)for m in range(1,9)for a in (0,1)for r in range(16)}
    assert set(oracles)=={(m,a,r)for m in range(1,9)for a in (0,1)for r in (0,15)}
    assert set(rows)=={(m,a,r,t)for m in range(1,9)for a in (0,1)for r in (0,15)for t in range(m)}
    out=[]
    for m in range(1,9):
        # Same input/weights/FP32 bits and same E1 FP64 sampled algorithm:
        # all first/last generic/dedicated oracle tuples must be EXACT, not
        # merely tolerable. Any changed compiler CPU oracle is diagnostic FAIL.
        assert all(oracles[m,a,r]==HIST_ORACLES[m]for a in (0,1)for r in (0,15))
        arms=[]
        for a in (0,1):
            vs=[samples[m,a,r]for r in range(16)]
            arms.append({k:{"p50":statistics.median(v[i]for v in vs),"p95":p95([v[i]for v in vs])}for i,k in enumerate(("gpu_ms","host_ms","encode_ms","commit_wait_ms","logical_GBps"))})
        out.append({"M":m,"generic":arms[0],"dedicated":arms[1],"gpu_ratio":arms[0]["gpu_ms"]["p50"]/arms[1]["gpu_ms"]["p50"]})
    return {"scope":"actual selected GDP only, K0 exact width","samples":len(samples),"row_hashes":len(rows),"sampled_oracles":len(oracles),"exact_same_M":True,"sampled_oracle_historical_exact":True,"commit_wait_ms_definition":"commit + waitUntilCompleted host wall, not commit return","cells":out,"bandwidth":"logical packed bytes/time only","full_model":"NOT_RUN"}
if __name__=="__main__":
    assert len(sys.argv)==3
    print(json.dumps(parse(sys.argv[1],sys.argv[2]),indent=2))
