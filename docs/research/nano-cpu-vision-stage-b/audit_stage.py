"""Audit one actual B stage success trace; selftest uses explicit synthetic events."""
import json,sys
from pathlib import Path
def audit(lines,request):
    def fields(l):return dict(x.split('=',1) for x in l.split() if '=' in x)
    def require(cond,why):
        if not cond:raise ValueError(why)
    host=[fields(l) for l in lines if 'VISION_HOST_EVENT ' in l and fields(l).get('request')==request]
    def one(seq,key,val):
        xs=[x for x in seq if x.get(key)==val];require(len(xs)==1,'expected one '+val);return xs[0]
    sent=one(host,'event','sent');handoff_host=one(host,'event','handoff_requested')
    require(sent['host_slot']=='-1' and int(handoff_host['host_slot'])>=0 and sent['rid']==handoff_host['rid'] and sent['native_pid']==handoff_host['native_pid'] and sent['gen']==handoff_host['gen'],'host pending/handoff ownership')
    ev=[(i,fields(l)) for i,l in enumerate(lines) if l.startswith('VISION_EVENT ') and fields(l).get('rid')==sent['rid'] and fields(l).get('pid')==sent['native_pid']]
    events=[x for _,x in ev]
    names=['lease_acquired','encoder_begin','encoder_cpu_complete','rows_retained','lease_released','handoff','prefill_begin','rows_released','done']
    ordered=[one(events,'event',n) for n in names]
    require(all(int(a['seq'])<int(b['seq']) and int(a['mono_ns'])<=int(b['mono_ns']) for a,b in zip(ordered,ordered[1:])),'event order')
    require(all(x['lease']==sent['rid'] for x in events),'lease identity')
    require(all(x['slot']=='-1' for x in ordered[:5]),'CPU stage must have no slot')
    native_slot=ordered[5]['slot'];require(int(native_slot)>=0 and all(x['slot']==native_slot for x in ordered[5:]),'native handoff slot identity')
    require(all(x['outcome']=='ok' for x in ordered[:-1]) and ordered[-1]['outcome'] in ('stop','length'),'native outcome')
    require(not any(x['event']=='encoder_gpu_fence' for x in events),'fake GPU fence')
    require(int(ordered[3]['row_bytes'])>0 and ordered[3]['row_bytes']==ordered[5]['row_bytes']==ordered[7]['row_bytes'],'exact retained row charge/release')
    lo=next(i for i,x in ev if x['event']=='encoder_begin');hi=next(i for i,x in ev if x['event']=='encoder_cpu_complete')
    timing=[fields(l) for l in lines[lo+1:hi] if 'projector_ms=' in l and 'backend=cpu' in l]
    require(bool(timing) and all(t['weight']=='q8_0' and int(t['cpu_workers']) in (1,2,4) and int(t['cpu_gemm_tiles'])>0 and all(float(t[k])==0 for k in ['commands','gpu_timestamps','gpu_ms','gpu_softmax_tiles']) for t in timing),'actual Q8 CPU zero-GPU timing')
    return {'verdict':'B_STAGE_RECEIPT_VALID_NOT_QUALITY_OR_CONCURRENCY_PASS','rid':sent['rid'],'host_slot':handoff_host['host_slot'],'native_slot':native_slot,'images':len(timing),'row_bytes':int(ordered[3]['row_bytes'])}
def selftest():
    names=['lease_acquired','encoder_begin','encoder_cpu_complete','rows_retained','lease_released','handoff','prefill_begin','rows_released','done']
    lines=['VISION_HOST_EVENT request=test gen=1 native_pid=123 rid=7 host_slot=-1 event=sent','VISION_HOST_EVENT request=test gen=1 native_pid=123 rid=7 host_slot=2 event=handoff_requested']
    for i,n in enumerate(names):
        if n=='encoder_cpu_complete':lines.append('[metal pixtral timing] projector_ms=3 backend=cpu weight=q8_0 cpu_workers=4 cpu_gemm_tiles=1 commands=0 gpu_timestamps=0 gpu_ms=0.000 gpu_softmax_tiles=0')
        lines.append(f'VISION_EVENT pid=123 rid=7 slot={-1 if i<5 else 1} lease=7 seq={i+1} mono_ns={100+i} event={n} outcome={"stop" if n=="done" else "ok"} row_bytes={6144 if n in ("rows_retained","handoff","rows_released") else 0}')
    assert audit(lines,'test')['native_slot']=='1' # distinct host/native slot ledgers
    for old,new in [('slot=-1 lease=7 seq=2','slot=0 lease=7 seq=2'),('slot=1 lease=7 seq=7','slot=2 lease=7 seq=7'),('commands=0 gpu_timestamps','commands=1 gpu_timestamps'),('event=rows_released outcome=ok row_bytes=6144','event=rows_released outcome=ok row_bytes=6145')]:
        bad=[l.replace(old,new) for l in lines]
        try:audit(bad,'test')
        except ValueError:pass
        else:raise AssertionError('negative accepted '+old)
    print('PASS B stage event auditor synthetic control and 4 negative controls')
if __name__=='__main__':
    if sys.argv[1:] == ['--selftest']:selftest()
    else:print(json.dumps(audit(Path(sys.argv[1]).read_text().splitlines(),sys.argv[2]),indent=2))
