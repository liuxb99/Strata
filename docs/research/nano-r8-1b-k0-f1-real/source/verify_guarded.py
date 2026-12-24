#!/usr/bin/env python3
"""Offline strict validation of root guarded run, no GPU or model read."""
from pathlib import Path
import sys,json,hashlib,re,math
from parse_real_gdp import parse
if not __debug__:raise RuntimeError("no -O")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    p=Path(p);r=json.loads((p/'result.json').read_text());i=json.loads((p/'input-receipt.json').read_text())
    mode=r['mode'];assert mode in ('width','real') and mode==i['mode'] and r['code']==0 and r['stopped'] is None
    assert r['wrapperVerifierSHA']==i['wrapperVerifierSHA']==sha(Path(__file__))
    assert r['librarySHA']==i['librarySHA']=='ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8'
    pins={'width':('9308021e150765970fedbea838706841238ae9b4ef038fe301d9f9e20884d1e0','2aff2585fc8bc662e5c8f6518341acfe2f809d3d52b54c12f80774dd18785b5d',None),
          'real':('5565c4d1371d5837d27cf606132926668a80e352aa3a149cef8a0160e5935bb7','5d323da526eddfb43f47c20a4f4085da313a7e3c40e89450ec69540768afbd9d','61167260f05db6e5654197cf74be544e607929e43303e7f8f4dfbc001144c57c')}
    assert tuple(r[k]for k in ('binarySHA','sourceSHA','parserSHA'))==tuple(i[k]for k in ('binarySHA','sourceSHA','parserSHA'))==pins[mode]
    assert i['deadlineSeconds']==30 and i['minAdmissionFreeBytes']==18*1024**3 and i['minRuntimeFreeBytes']==16*1024**3
    assert i['existingModelBytes']==(0 if mode=='width' else 40598237632)
    assert r['stdoutSHA']==sha(p/'stdout.log') and r['stderrSHA']==sha(p/'stderr.log') and r['samplesSHA']==sha(p/'samples.jsonl') and not(p/'stderr.log').read_bytes()
    baseline=i['baseline'];samples=[json.loads(l)for l in(p/'samples.jsonl').read_text().splitlines()]
    assert len(samples)>=2 and baseline['freeBytes']>=18*1024**3 and samples[0]['freeBytes']>=18*1024**3
    assert all(s['pressure']==1 and s['freeBytes']>=16*1024**3 and s['swapout']==baseline['swapout'] and s['running']==s['queued']==0 for s in [baseline]+samples)
    assert math.isfinite(r['elapsedSeconds']) and 0<r['elapsedSeconds']<=35
    if mode=='real':
        assert sha(Path(__file__).with_name('parse_real_gdp.py'))==pins[mode][2]
        v=parse(p/'stdout.log','0')
    else:
        lines=(p/'stdout.log').read_text().splitlines();assert len(lines)==33
        cases=set()
        for l in lines[:-1]:
            m=re.fullmatch(r'K0_F1_CASE jobs=(\d+) M=(\d+) tiles=(\d+) exact=1 guards=1 weights_unchanged=1',l);assert m,l
            jobs,width,tiles=map(int,m.groups());assert tiles=={1:2,2:3,4:7,6:9}[jobs] and (jobs,width) not in cases
            cases.add((jobs,width))
        assert cases=={(j,m)for j in (1,2,4,6)for m in range(1,9)}
        assert lines[-1]=='PASS K0 F1 exact-width native synthetic cases=32 words=33792 no_model=1 timing=NOT_MEASURED'
        v={'scope':'synthetic native exact-width only','cases':32,'words':33792,'timing':'NOT_MEASURED'}
    return {'mode':mode,'receipt_verified':True,'resource_samples':len(samples),'min_free_bytes':min(s['freeBytes']for s in samples),'swapout_delta':0,'result':v}
if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(verify(sys.argv[1]),indent=2))
