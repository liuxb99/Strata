#!/usr/bin/env python3
"""ROOT-ONLY approved bounded real selected-GDP runner; never launch service or full model."""
from pathlib import Path
import subprocess as sp, re, json, os, time, datetime, hashlib, sys, stat
if not __debug__:raise RuntimeError("Do not use -O")
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
home=Path.home()
src=Path(os.environ['F1_REVIEWED_SOURCE_ROOT'])
docs=src/'docs/research/nano-r81-f1-q8-multi'
b=Path(os.environ['F1_REVIEWED_BINARY'])
model=Path(os.environ['F1_EXISTING_MODEL'])
msl=src/'engine/src/nemochonk/pack/metal/nc_kernels.metal'
pins={b:'0d77aa8645b43cff4726710cddf45247e25276e5e93ffe137f46fa0ab6b3fd6e',
      docs/'real_gdp_bench.mm':'4e91edd74905a011ceacebe5d884dcddc0813ae91507ff5ff87baa8c124960c1',
      docs/'parse_real_gdp.py':'f3e2e291333ec9ee9d47167edf66a38f9666beb4c08dc946f57f5494eb29fb0e',
      msl:'796a665921b13a553dc06d196c8a9a6c592357706cc1ec810b4967d67603745e'}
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
    require(len(sys.argv)==3 and sys.argv[1]=='--root-approved-f1-real',"explicit root invocation required")
    out=Path(sys.argv[2]);require(out.is_absolute() and not out.exists(),"fresh absolute output directory required")
    for p,h in pins.items():require(p.is_file() and sha(p)==h,"pinned file mismatch: "+p.name)
    st=model.stat();require(stat.S_ISREG(st.st_mode) and st.st_size==40598237632,"existing model size/type")
    # No model hashing or tensor read here. Benchmark itself verifies exact six
    # selected packed/permuted matrix hashes against historical E1 before GPU work.
    first=sample();require(safe(first,first['swapout']),"formal idle/free/pressure gate")
    out.mkdir(mode=0o700,parents=False)
    with (out/'input-receipt.json').open('x') as f:
        json.dump(dict(binarySHA=pins[b],sourceSHA=pins[docs/'real_gdp_bench.mm'],parserSHA=pins[docs/'parse_real_gdp.py'],librarySHA=pins[msl],existingModelBytes=st.st_size,
                       modelPayloadScope='six selected GDP matrices only, 60475392 bytes; exact packed hashes in benchmark',minFreeBytes=FLOOR,deadlineSeconds=DEADLINE,baseline=first),f,indent=2);f.write('\n')
    reason=None;rc=None;proc=None;start=time.monotonic()
    with (out/'stdout.log').open('xb') as so,(out/'stderr.log').open('xb') as se,(out/'samples.jsonl').open('x') as log:
        def record(s):
            log.write(json.dumps(s)+'\n');log.flush()
        try:
            s=sample();record(s);require(safe(s,first['swapout']),"fresh pre-spawn gate")
            proc=sp.Popen([str(b),'--root-exclusive-f1-reviewed',str(model),str(msl)],stdout=so,stderr=se,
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
    receipt=dict(code=rc,stopped=reason,elapsedSeconds=time.monotonic()-start,binarySHA=pins[b],
        sourceSHA=pins[docs/'real_gdp_bench.mm'],parserSHA=pins[docs/'parse_real_gdp.py'],librarySHA=pins[msl],
        stdoutSHA=sha(out/'stdout.log'),stderrSHA=sha(out/'stderr.log'),samplesSHA=sha(out/'samples.jsonl'),
        scope='real selected Q8 GDP layer0, fixed synthetic input; no full model/serve; parser separate')
    with (out/'result.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt),flush=True)
    return 0 if rc==0 and reason is None else 1
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print("F1_WRAPPER_BLOCKED",str(e),file=sys.stderr);sys.exit(2)
