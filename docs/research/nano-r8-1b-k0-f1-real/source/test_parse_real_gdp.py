#!/usr/bin/env python3
"""Synthetic parser fixtures only, not a native timing or actual weight read."""
from pathlib import Path
from tempfile import TemporaryDirectory
from parse_real_gdp import parse,EXPECTED_WEIGHTS,HIST_ORACLES,refrows
def synth():
    z=["F1_META library_sha256=ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8 symbols=243 actual_weight=1 synthetic_input=1 full_precision_accum=1 scope=selected_GDP_only exact_width=1 warmup=2 iters=16"]
    for k,(b,p,h) in EXPECTED_WEIGHTS.items():z.append(f"F1_WEIGHT name={k} bytes={b} permD={p} sha256={h}")
    z.append("F1_SCOPE case=gdp_layer0_split weight_bytes=60475392 actual_weight_buffer=60475392 x_bytes=98304 y_bytes=592960 device_before=507904 device_after_buffers=61702144 input_sha256=0508b5804091f7c24bd9f716e414e964aeef2ccda158bdbfd9280009462987ab")
    hashes=refrows()
    for m in range(1,9):
        for a in (0,1):
            for r in range(16):
                lo=1+((m*2+a)*16+r)*.01; g=.30 if a==0 else .25; hi=lo+g/1000
                enc=.02;commit=g+.08;host=enc+commit
                z.append(f"F1_SAMPLE M={m} on={a} rep={r} status=4 gpu_start={lo:.17g} gpu_end={hi:.17g} gpu_ms={g:.17g} host_ms={host:.17g} encode_ms={enc:.17g} commit_ms={commit:.17g} logical_bytes=60475392 logical_GBps={60.475392/g:.17g} exact=1")
                if r in (0,15):
                    u=HIST_ORACLES[m]
                    z.append(f"F1_CPU_ORACLE M={m} on={a} rep={r} sample_count={m*32} "+" ".join(f"{k}={v:.17g}"for k,v in zip(("max_abs","relative_l2","max_ref_abs","max_output_abs"),u))+" oracle_scope=sampled_rows_only")
                    for t in range(m):z.append(f"F1_ROW M={m} on={a} rep={r} row={t} logits_sha256={hashes[m,t]} historical_exact=1")
    z.append("F1_COMPLETE selected_GDP_only=1 full_model=NOT_RUN routed_experts=NOT_RUN exact_same_M=1 weight_unchanged=1 logical_bandwidth_only=1")
    return z
def changed(lines,prefix,field,value):
    z=list(lines)
    i=next(i for i,l in enumerate(z)if l.startswith(prefix))
    parts=z[i].split();j=next(j for j,s in enumerate(parts)if s.startswith(field+"="));parts[j]=field+"="+value;z[i]=" ".join(parts);return z
with TemporaryDirectory() as td:
    p=Path(td)/"SYNTHETIC_NOT_ACTUAL.log"
    z=synth();p.write_text("\n".join(z)+"\n")
    report=parse(p,"0");assert report["samples"]==256 and report["row_hashes"]==144 and report["sampled_oracles"]==32 and report["sampled_oracle_historical_exact"]
    negative=[
      ("missing_complete",z[:-1],"0"),("bad_exit",z,"2"),
      ("wrong_weight",changed(z,"F1_WEIGHT","sha256","0"*64),"0"),
      ("wrong_shader",changed(z,"F1_META","library_sha256","0"*64),"0"),
      ("bad_gpu_fence",changed(z,"F1_SAMPLE","status","5"),"0"),
      ("bad_gpu_time",changed(z,"F1_SAMPLE","gpu_ms","0.1"),"0"),
      ("bad_host_split",changed(z,"F1_SAMPLE","commit_ms","0.1"),"0"),
      ("bad_logical_bw",changed(z,"F1_SAMPLE","logical_GBps","0.1"),"0"),
      ("missing_sample",[l for i,l in enumerate(z)if i!=next(j for j,v in enumerate(z)if v.startswith("F1_SAMPLE"))],"0"),
      ("duplicate_sample",z[:-1]+[next(l for l in z if l.startswith("F1_SAMPLE"))]+z[-1:],"0"),
      ("row_hash_mismatch",changed(z,"F1_ROW","logits_sha256","0"*64),"0"),
      ("fp64_mismatch",changed(z,"F1_CPU_ORACLE","max_abs","0.000000001"),"0"),
      ("fp64_nan",changed(z,"F1_CPU_ORACLE","relative_l2","nan"),"0"),
      ("alloc_over",changed(z,"F1_SCOPE","device_after_buffers",str(1<<30)),"0"),
      ("weight_mutated",changed(z,"F1_COMPLETE","weight_unchanged","0"),"0"),
      ("model_claim",changed(z,"F1_COMPLETE","full_model","PASS"),"0")]
    for name,case,rc in negative:
        p.write_text("\n".join(case)+"\n")
        try:parse(p,rc)
        except (AssertionError,KeyError,ValueError):continue
        raise AssertionError("accepted negative "+name)
    print(f"PASS SYNTHETIC F1 parser 1 positive/{len(negative)} negatives; exact historical FP64, no actual performance evidence")
