"""CPU-only parse of Nano X0 log (capture both stderr and stdout)."""
import argparse, json, math, pathlib, statistics
from collections import defaultdict

def fields(line):
    return dict(w.split("=",1) for w in line.split()[1:] if "=" in w)

def p95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1]

def summarize(path, profile=None, bench_bytes=None):
    groups=defaultdict(list); rids={}; samples=[]; meta=[]; parity=[]
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("X0_META "):meta.append(fields(line))
        elif line.startswith("X0_SAMPLE "):samples.append(fields(line))
        elif line.startswith("X0_PARITY "):parity.append(fields(line))
        elif line.startswith("RID_GPU ") and "phase=x0_forward " in line:
            f=fields(line);rid=int(f["rid"])
            if rid in rids:raise ValueError("duplicate GPU sample id")
            rids[rid]=f
    if len(meta)!=1 or meta[0]["mode"]!="timing" or int(meta[0]["iters"])!=200:raise ValueError("invalid timing metadata")
    if len(samples)!=800 or len(rids)!=800 or len({s["rid"] for s in samples})!=800:raise ValueError("expected exactly 800 paired samples")
    for s in samples:
        t=int(s["t"]);g=rids[int(s["rid"])]
        gpu=(float(g["gpu_end"])-float(g["gpu_start"]))*1000
        host=float(s["host_total_ms"]);wait=float(s["host_commit_wait_ms"])
        if not all(math.isfinite(x) for x in (gpu,host,wait)) or not 0<gpu<=wait+.05 or not 0<wait<=host+.05 or int(g["status"])!=4 or int(g["pos"])!=8:
            raise ValueError("invalid fence, timing or position")
        groups[t].append((gpu,host,wait))
    if set(groups)!=set(range(1,5)) or any(len(v)!=200 for v in groups.values()):raise ValueError("missing T samples")
    if {(int(k["t"]),int(k["rep"])) for k in parity}!={(t,r) for t in range(1,5) for r in (0,199)} or len(parity)!=8:
        raise ValueError("missing parity records")
    if any(int(k["nonfinite"]) or int(k["repeat_equal"])!=1 or (int(k["t"])==1 and int(k["bit_diffs"])) for k in parity):raise ValueError("wrong same-path numeric outputs")
    size=int(meta[0]["head_q8_logical_bytes_per_forward"])
    rows={}
    for t, vals in sorted(groups.items()):
        gt,ht,wt=zip(*vals)
        med=statistics.median(gt)
        rows[t]={"gpu_p50_ms":med,"gpu_p95_ms":p95(gt),"host_p50_ms":statistics.median(ht),"host_wait_p50_ms":statistics.median(wt),
                 "gpu_p50_per_row_ms":med/t,"head_effective_logical_GBps_whole_forward_denominator":size/(1e6*med),
                 "head_matmul_equivalent_TFLOPs_whole_forward_denominator":2*262144*3072*t/(1e9*med)}
        if bench_bytes is not None:rows[t]["assumed_logical_model_GBps"] = bench_bytes[t-1]/(1e6*med)
    kernels={}
    if profile:
        pr=[];stage=defaultdict(dict)
        for line in pathlib.Path(profile).read_text().splitlines():
            if line.startswith("X0_META "):pr.append(fields(line))
            if line.startswith("X0_KERNEL "):
                k=fields(line);t=int(k["t"]); n=k["name"].lower();ms=float(k["total_ms"])
                if not math.isfinite(ms) or not ms>=0 or int(k["calls"])<=0:
                    raise ValueError("invalid kernel stage timing")
                group="gemm" if "gemm" in n else "gemv" if "gemv" in n else "other"
                a=stage[t].setdefault(group,{"calls":0,"ms":0.})
                a["calls"]+=int(k["calls"]);a["ms"]+=ms
        if len(pr)!=1 or pr[0]["mode"]!="stage-profile" or set(stage)!=set(range(1,5)):
            raise ValueError("incomplete non-comparable stage profile")
        kernels={t:{"gemv":a.get("gemv"),"gemm":a.get("gemm"),"other":a.get("other")} for t,a in sorted(stage.items())}
    return {"scope":"full real model same-slot fixed-window target forward, no cross-slot or service benchmark",
            "synthetic_prior":"f4758dac unchanged; not rerun","physical_dram_bandwidth":"NOT_VERIFIED","gpu_core_utilization":"NOT_VERIFIED",
            "total_model_weight_bytes":"NOT_VERIFIED unless explicitly supplied as a theoretical ledger",
            "q8_head_logical_unique_weight_bytes_per_forward":size,"head_rate_caveat":"denominator is full forward GPU span, not isolated head throughput; logical bytes are not DRAM reads",
            "t4_over_t1_p50_gpu":rows[4]["gpu_p50_ms"]/rows[1]["gpu_p50_ms"],"timing":rows,
            "separate_instrumented_profile":kernels if profile else "NOT_VERIFIED, no profile receipt",
            "stage_profile_caveat":"NC_PROF uses one encoder per dispatch, so do not add this to baseline or call utilization; absent GEMM family means no counted GEMM, not an optimization",
            "parity_records":parity}

def main():
    p=argparse.ArgumentParser();p.add_argument("timing");p.add_argument("--profile");p.add_argument("--out");p.add_argument("--ledger-bytes",type=int,nargs=4);a=p.parse_args()
    if a.ledger_bytes and not all(x>0 for x in a.ledger_bytes):p.error("bad logical byte estimate")
    s=json.dumps(summarize(a.timing,a.profile,a.ledger_bytes),indent=2,allow_nan=False)
    if a.out:pathlib.Path(a.out).write_text(s+"\n")
    print(s)
if __name__=="__main__":main()
