#!/usr/bin/env python3
"""ROOT-ONLY approved bounded K0+F1 exact-width fixture or real selected-GDP runner; never launch service or full model."""
from pathlib import Path
import subprocess as sp, re, json, os, time, datetime, hashlib, sys, stat
if not __debug__:raise RuntimeError("Do not use -O")
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
home=Path.home()
src=home/'AI/nano-r81-k0-f1-combined-20261225'
docs=src/'docs/research/nano-r81-k0-f1'
build=home/'AI/nano-r81-k0-f1-host-build.Jm9DHUtW'
width=build/'width-fixture'
real=build/'real-gdp-bench'
model=home/'AI/Strata-data/models/Nano-R1/Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf'
msl=src/'engine/src/nemochonk/pack/metal/nc_kernels.metal'
common={msl:'ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8',
        docs/'verify_guarded.py':'b3e90f920913563473af34940c64671a4e5032b538838618db654c5a23a69e7a'}
width_pins={width:'9308021e150765970fedbea838706841238ae9b4ef038fe301d9f9e20884d1e0',
            docs/'width_fixture.mm':'2aff2585fc8bc662e5c8f6518341acfe2f809d3d52b54c12f80774dd18785b5d'}
real_pins={real:'5565c4d1371d5837d27cf606132926668a80e352aa3a149cef8a0160e5935bb7',
           docs/'real_gdp_bench.mm':'5d323da526eddfb43f47c20a4f4085da313a7e3c40e89450ec69540768afbd9d',
           docs/'parse_real_gdp.py':'61167260f05db6e5654197cf74be544e607929e43303e7f8f4dfbc001144c57c'}
ADMISSION=18*1024**3
FLOOR=16*1024**3
DEADLINE=30
def call(cmd):return sp.check_output(cmd,timeout=4,text=True)
def sample():
    p=int(call(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level']).strip())
    v=call(['/usr/bin/vm_stat'])
    require('page size of 16384 bytes' in v.splitlines()[0],"page size changed")
    f=int(re.search(r'^Pages free:\s*(\d+)\.',v,re.M)[1])*16384
    sw=int(re.search(r'^Swapouts:\s*(\d+)\.',v,re.M)[1])
    m=json.loads(call(['/usr/bin/curl','-fsS','--max-time','3','http://127.0.0.1:8080/metrics?memory_ledger=1']))
    require(m['engine']['slots']==4 and m['engine']['kv']=='q4_0' and m['engine']['images']==1,"formal engine shape")
    require(m['memoryLedger']['nativeWeightReceipt']['mappedWeights']['main']['mode']=='shared-ro',"formal model ownership")
    return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pressure=p,freeBytes=f,swapout=sw,running=m['live']['running'],queued=m['live']['queued'])
def safe(s,sw):
    return s['pressure']==1 and s['freeBytes']>=FLOOR and s['swapout']==sw and s['running']==s['queued']==0
def main():
    require(len(sys.argv)==4 and sys.argv[1]=='--root-approved-k0-f1' and sys.argv[2] in ('width','real'),"explicit root mode required")
    mode=sys.argv[2]
    out=Path(sys.argv[3]);require(out.is_absolute() and not out.exists(),"fresh absolute output directory required")
    pins=common|(width_pins if mode=='width' else real_pins)
    for p,h in pins.items():require(p.is_file() and sha(p)==h,"pinned file mismatch: "+p.name)
    if mode=='width':
        binary=width;source=docs/'width_fixture.mm';argv=[str(binary),'--run-k0-f1-width-only',str(msl),pins[msl]]
        scope='synthetic exact-width Q8 fixture only, no model'
        parser=None;modelbytes=0
    else:
        binary=real;source=docs/'real_gdp_bench.mm';parser=docs/'parse_real_gdp.py'
        st=model.stat();require(stat.S_ISREG(st.st_mode) and st.st_size==40598237632,"existing model size/type")
        modelbytes=st.st_size
        argv=[str(binary),'--root-exclusive-k0-f1-reviewed',str(model),str(msl)]
        scope='selected real GDP six Q8 matrices only, 60475392 bytes; synthetic input'
    first=sample();require(safe(first,first['swapout']) and first['freeBytes']>=ADMISSION,"formal idle/free/pressure admission gate")
    out.mkdir(mode=0o700,parents=False)
    with (out/'input-receipt.json').open('x') as f:
        json.dump(dict(mode=mode,binarySHA=pins[binary],sourceSHA=pins[source],parserSHA=pins[parser] if parser else None,wrapperVerifierSHA=pins[docs/'verify_guarded.py'],librarySHA=pins[msl],existingModelBytes=modelbytes,
                       modelPayloadScope=scope,minAdmissionFreeBytes=ADMISSION,minRuntimeFreeBytes=FLOOR,deadlineSeconds=DEADLINE,baseline=first),f,indent=2);f.write('\n')
    reason=None;rc=None;proc=None;start=time.monotonic()
    with (out/'stdout.log').open('xb') as so,(out/'stderr.log').open('xb') as se,(out/'samples.jsonl').open('x') as log:
        def record(s):
            log.write(json.dumps(s)+'\n');log.flush()
        try:
            s=sample();record(s);require(safe(s,first['swapout']) and s['freeBytes']>=ADMISSION,"fresh pre-spawn admission gate")
            proc=sp.Popen(argv,stdout=so,stderr=se,
                env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin','HOME':str(home),'TMPDIR':os.environ.get('TMPDIR','/tmp')})
            start=time.monotonic()
            while proc.poll() is None:
                try:proc.wait(timeout=1)
                except sp.TimeoutExpired:pass
                if proc.poll() is None:
                    if time.monotonic()-start>=DEADLINE:
                        reason='bounded deadline';break
                    try:
                        s=sample();record(s)
                        if not safe(s,first['swapout']):reason='resource or formal live request gate';break
                        if time.monotonic()-start>=DEADLINE:reason='bounded deadline';break
                    except Exception:reason='sensor/health unavailable';break
                else:break
        except Exception as e:
            reason=reason or ('scope/launch error: '+type(e).__name__)
        finally:
            if proc is not None and proc.poll() is None:
                # Only the exact owned benchmark child; never SIGKILL or touch 8080.
                try:proc.terminate()
                except ProcessLookupError:pass
                try:proc.wait(timeout=15)
                except sp.TimeoutExpired:reason=(reason or 'stop requested')+'; owned child not drained'
            if proc is not None:rc=proc.poll()
            try:
                s=sample();record(s)
                if not safe(s,first['swapout']):reason=reason or 'post-run resource gate'
            except Exception:reason=reason or 'post-run sensors unavailable'
    receipt=dict(mode=mode,code=rc,stopped=reason,elapsedSeconds=time.monotonic()-start,binarySHA=pins[binary],
        sourceSHA=pins[source],parserSHA=pins[parser] if parser else None,wrapperVerifierSHA=pins[docs/'verify_guarded.py'],librarySHA=pins[msl],
        stdoutSHA=sha(out/'stdout.log'),stderrSHA=sha(out/'stderr.log'),samplesSHA=sha(out/'samples.jsonl'),
        scope=scope+'; no full model or serve; parser separate')
    with (out/'result.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt),flush=True)
    return 0 if rc==0 and reason is None else 1
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print("K0_F1_WRAPPER_BLOCKED",str(e),file=sys.stderr);sys.exit(2)
