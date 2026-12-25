#!/usr/bin/env python3
"""OFFLINE SYNTHETIC fixtures only; no native engine or OS measurements."""
import importlib.util,json,hashlib,pathlib,tempfile,copy,sys
root=pathlib.Path(__file__).parent
def load(d):
 spec=importlib.util.spec_from_file_location('val',d/'validate-function.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v
def write(p,x):p.write_text(json.dumps(x))
def make(d,arm,v):
 plan=json.loads((v.ROOT/'plan.json').read_text());cfg=plan['config'];B=cfg['banks'][arm];d.mkdir();rows=[];active={};wait={};loans={};genc=[0]*4;ns=0;ticket=0;cb=100;host=10000000000;cursor=0;ready_host=host
 def emit(lane,line):
  rows.append(dict(seq=len(rows)+1,host_ns=host,lane=lane,line=line))
 def event(kind,r=None,phase='private',bank=-1,chunk=0,cap=16,shape=None,**kw):
  nonlocal ns
  ns+=1;z=dict(seq=ns,mono_ns=ns*100,event=kind,phase=phase,registry_ok=1,pool_busy=len(loans),waiters=len(wait),registered=len(active))
  if r:z.update(slot=r['slot'],rid=r['rid'],gen=r['gen'],chunk=chunk,bank=bank,cap=cap)
  if bank>=0:z['bank_id']=8000+bank
  if shape:z.update(pos=shape[0],rows=shape[1],total=shape[2],first_cell=0,spec=int(r.get('temperature','0')=='0'),image=0)
  z.update(kw);emit('stderr','P1_ACTIVE_EVENT '+' '.join(f'{k}={x}' for k,x in z.items()));return ns
 emit('stderr','native_multi_ready_gate actual=45000000000 reserve_including_vision=10737418240 limit=91268055040 allowed=1')
 emit('stdout','INFO engine=strata-nemochonk-rid-1 backend=metal slots=4 chunk=2048 mtp=1 spec=dmtp5-independent-unverified images=1 kv=q4_0')
 emit('stdout','READY 262144 stop multi=4')
 done=0
 for group in plan['groups']:
  if arm not in group['arms']:continue
  host+=1000000000;emit('meta','GROUP '+group['label']);rr=copy.deepcopy(group['requests']);target=None
  for i,r in enumerate(rr):
   slot=cursor;cursor=(cursor+1)%4;r.update(slot=slot,gen=genc[slot]+1,p=0);genc[slot]+=1;emit('input',v.input_line(r))
  for r in rr:active[r['slot']]=r;event('claim',r)
  while any(r['p']<r['n'] and r is not target for r in rr):
   pending=[]
   for r in rr:
    if r['p']>=r['n'] or r is target:continue
    p=r['p'];t=min(2048,r['n']-p);sh=(p,t,r['n'])
    if t<=16:
     trig=event('small_ready',r,shape=sh);r['p']+=t
     if group['mode']=='stop_small' and target is None:
      target=r;emit('meta',f"STOP_TARGET rid={r['rid']} phase=private native_seq={trig}");emit('input',f"STOP {r['rid']}")
      event('stop_seen',r);cb+=1;event('final_stop',r,shape=sh,private_cb=cb,private_fence='complete')
     continue
    ticket+=1;wait[r['slot']]=(r,ticket,sh)
    trig=event('wait',r,'waiting',chunk=ticket,shape=sh)
    if group['mode']=='stop_wait' and len(loans)==B and target is None:
     target=r;emit('meta',f"STOP_TARGET rid={r['rid']} phase=waiting native_seq={trig}");emit('input',f"STOP {r['rid']}")
     event('stop_seen',r,'waiting',chunk=ticket,shape=sh);del wait[r['slot']];event('wait_cancel',r,chunk=ticket,shape=sh);continue
    pending.append(r['slot'])
    if len(loans)<B and len(wait)==1:
     bank=next(i for i in range(B) if i not in loans);del wait[r['slot']];loans[bank]=(r,ticket,sh);event('acquire',r,'reserved',bank,ticket,shape=sh);trig=event('bound',r,'bound',bank,ticket,2048,sh)
     if group['mode']=='stop_bound' and target is None:
      target=r;emit('meta',f"STOP_TARGET rid={r['rid']} phase=bound native_seq={trig}");emit('input',f"STOP {r['rid']}");event('stop_seen',r,'bound',bank,ticket,2048,sh)
   while loans or wait:
    if not loans:
     while wait and len(loans)<B:
      slot=next(iter(wait));r,ch,sh=wait.pop(slot);bank=next(i for i in range(B) if i not in loans);loans[bank]=(r,ch,sh);event('acquire',r,'reserved',bank,ch,shape=sh);event('bound',r,'bound',bank,ch,2048,sh)
    bank=next(iter(loans));r,ch,sh=loans[bank];p,t,N=sh;last=p+t==N;end=p+t-int(last);buf=20000+bank;spec=r.get('temperature','0')=='0'
    for stage,sp,sr,off,ids,src,dst in [('Main',p,t,0,0,1000,buf if spec else 0)]+([('MtpTail',p,end-p,0,3000,buf,4000)] if end>p and spec else [])+([('FinalCopy',p+t-1,1,(t-1)*3072*4,0,buf,5000)] if last and spec else []):
     cb+=1;event('stage',r,'bound',bank,ch,2048,(sp,sr,N),stage=stage,fence='complete',cb=cb,src=src,dst=dst,idsm=ids,src_off=off,dst_off=0)
    del loans[bank];event('release',r,'private',bank,ch,16,sh);r['p']+=t
    if r is target and last:event('final_stop',r,shape=sh)
  host+=100000000
  for r in rr:
   rid=r['rid']; N=r['n']
   if r is not target:
    emit('stdout',f'PP {rid} {N} {N} 1 1'); tok=int(r['inputSHA'][:6],16)%262144;emit('stdout',f'T {rid} {tok}');emit('stdout',f'T {rid} {(tok+1)%262144}')
   del active[r['slot']];event('terminal',r);emit('stdout',f'DONE {rid} '+(f'0 {N} 1 0 stopped 0 0 0' if r is target else f'2 {N} 1 1 length {int(r.get("temperature","0")=="0")} {int(r.get("temperature","0")=="0")} 0'));done+=1
  emit('meta','GROUP_DONE '+group['label'])
 emit('input','QUIT');event('quiescent');host+=1000;emit('meta','CHILD_EXIT rc=0');exit_host=host;emit('meta','COMPLETE')
 inp=dict(arm=arm,banks=B,planSHA=v.sha(v.ROOT/'plan.json'),candidateSHA='a'*64,ownedNativePid=1234,sourceSHA=v.sha(v.ROOT/'native_driver.py'),config=cfg,ownedNativeStartIdentity='SYNTHETIC-BIRTH',absoluteWindowStartNs=1,absoluteWindowEndNs=exit_host+10**10,restoreReserveNs=10**9,nativeStartedNs=1000,readyLimitBytes=91268055040)
 write(d/'input-receipt.json',inp)
 (d/'events.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
 write(d/'result.json',dict(arm=arm,rc=0,eventsSHA=v.sha(d/'events.jsonl'),inputSHA=v.sha(d/'input-receipt.json'),doneCount=done))
 mem=[dict(phase=p,pressure=1,swapout=100,freeBytes=5*2**30,fileBackedBytes=2,wiredBytes=3,anonymousBytes=4,compressedPhysicalBytes=5,compressedLogicalBytes=6,swapUsedBytes=7,footprintBytes=8) for p in ('cold','ready','during','after','restored')]
 for m,t in zip(mem,(10000,ready_host+1,ready_host+2,exit_host+1,exit_host+2)):
  m.update(mono_ns=t,ownedNativePid=1234,ownedNativeStartIdentity='SYNTHETIC-BIRTH',processState='owned' if m['phase'] in ('cold','ready','during') else 'exited' if m['phase']=='after' else 'production',productionIdentity='SYNTHETIC-ORIGINAL')
  if m['phase']=='after':m['footprintBytes']=0
 (d/'memory.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in mem));(d/'root-evidence.txt').write_text('SYNTHETIC OFFLINE ONLY\n');pin=dict(profileSHA='b'*64,plistSHA='c'*64,binarySHA='d'*64,argvSHA='e'*64,label='synthetic',ancestry=['synthetic']);write(d/'memory-receipt.json',dict(arm=arm,ownedNativePid=1234,candidateSHA='a'*64,eventsSHA=v.sha(d/'events.jsonl'),memorySHA=v.sha(d/'memory.jsonl'),**{k:inp[k] for k in ('ownedNativeStartIdentity','absoluteWindowStartNs','absoluteWindowEndNs','restoreReserveNs','nativeStartedNs','readyLimitBytes')},nativeExitedNs=exit_host,productionRestoredNs=exit_host+2,productionHealthy=True,productionIdentityBefore='SYNTHETIC-ORIGINAL',productionIdentityAfter='SYNTHETIC-ORIGINAL',telemetrySource='root-native-os',candidateReaped=True,exclusiveOwnedChild=True,noSecondModel=True,passive8080Vacant=True,passive8080VacantNs=2,passive8080EvidenceSHA='b'*64,candidateBinarySHA='a'*64,productionPinBefore=pin,productionPinAfter=pin,rootEvidenceSHA=v.sha(d/'root-evidence.txt')))
def main():
 d=pathlib.Path(tempfile.mkdtemp(prefix='OFFLINE_SYNTHETIC_P1_',dir=root));print(d)
 for mode in ('short',):
  v=load(root if mode=='full' else root/'short');p=json.loads((v.ROOT/'plan.json').read_text());arms={}
  for a in ('p4a','p2','p1','p4b'):
   target=d/(mode+'-'+a);make(target,a,v);arms[a]=v.arm_validate(target,p,a)
  print(mode,v.compare(arms)['verdict'])
  for label,predicate,transform in [
   ('missing-fence',lambda x:'event=stage ' in x['line'],lambda x:x['line'].replace('fence=complete','fence=unknown')),
   ('wrong-bank-id',lambda x:'event=bound ' in x['line'],lambda x:x['line'].replace('bank_id=8000','bank_id=9999')),
   ('short-private-fence',lambda x:'event=final_stop ' in x['line'] and 'private_fence=complete' in x['line'],lambda x:x['line'].replace('private_fence=complete','private_fence=unknown')),
   ('short-private-cb',lambda x:'event=final_stop ' in x['line'] and 'private_cb=' in x['line'],lambda x:__import__('re').sub(r'private_cb=\d+','private_cb=0',x['line'])),
   ('missing-final-stop',lambda x:'event=final_stop ' in x['line'],lambda x:x['line'].replace('event=final_stop ','event=unknown ')),
   ('ready-reserve',lambda x:x['line'].startswith('native_multi_ready_gate '),lambda x:x['line'].replace('10737418240','1000000000')),
   ('late-cancel-token',lambda x:x['line'].startswith('DONE ') and ' stopped ' in x['line'],lambda x:x['line'].replace(' 0 ',' 1 ',1)),
   ('wrong-stop-phase',lambda x:'event=stop_seen phase=bound' in x['line'],lambda x:x['line'].replace('phase=bound','phase=private')),
   ('foreign-gen',lambda x:'event=release ' in x['line'],lambda x:x['line'].replace('gen=1 ','gen=0 ')),
   ('quiescence',lambda x:'event=quiescent ' in x['line'],lambda x:x['line'].replace('registered=0','registered=1')),
   ('no-reuse-proof',lambda x:x['line'].startswith('DONE '),lambda x:x['line'][:-1]+'1'),
  ]:
   z=d/(mode+'-negative-'+label);make(z,'p1',v);ev=z/'events.jsonl';events=[json.loads(x) for x in ev.read_text().splitlines()];found=False
   for x in events:
    if predicate(x) and transform(x)!=x['line']:x['line']=transform(x);found=True;break
   assert found,label
   ev.write_text(''.join(json.dumps(x)+'\n' for x in events))
   for name in ('result.json','memory-receipt.json'):
    f=z/name;data=json.loads(f.read_text());data['eventsSHA']=v.sha(ev);write(f,data)
   try:v.arm_validate(z,p,'p1')
   except ValueError:print(mode,label,'REJECTED')
   else:raise AssertionError(label)
  for name,k,value in [('wrong-window','absoluteWindowEndNs',1),('identity-drift','ownedNativeStartIdentity','FOREIGN'),('restore-missing','productionHealthy',False),('port-not-vacant','passive8080Vacant',False)]:
   z=d/(mode+'-negative-'+name);make(z,'p1',v);f=z/'memory-receipt.json';a=json.loads(f.read_text());a[k]=value;write(f,a)
   try:v.arm_validate(z,p,'p1')
   except ValueError:print(mode,name,'REJECTED')
   else:raise AssertionError(name)
  for label in ('cancel-token-with-count','peer-draft-drift','future-chunk-after-stop','wrong-replay-slot'):
   z=d/(mode+'-negative-'+label);make(z,'p1',v);ev=z/'events.jsonl';events=[json.loads(x) for x in ev.read_text().splitlines()]
   if label=='cancel-token-with-count':
    i=next(i for i,x in enumerate(events) if x['line'].startswith('DONE ') and ' stopped ' in x['line'])
    a=events[i]['line'].split();a[2]='1';events[i]['line']=' '.join(a);events.insert(i,dict(events[i],line='T '+a[1]+' 123'))
   elif label=='peer-draft-drift':
    i=next(i for i,x in enumerate(events) if x['line'].startswith('DONE 173 '));a=events[i]['line'].split();a[8]='2';events[i]['line']=' '.join(a)
   elif label=='future-chunk-after-stop':
    i=next(i for i,x in enumerate(events) if 'event=final_stop ' in x['line']);events[i]['line']=events[i]['line'].replace('event=final_stop ','event=small_ready ')
   else:
    # Preserve syntactic receipt but corrupt one replay RID's actual slot.
    rr=next(r for g in p['groups'] for r in g['requests'] if r['key']=='greedy-replay');rid=rr['rid']
    for x in events:
     if 'P1_ACTIVE_EVENT ' in x['line'] and f' rid={rid} ' in x['line']:
      import re
      x['line']=re.sub(r' slot=(\d+) ',lambda m:f' slot={(int(m[1])+1)%4} ',x['line'])
   for i,x in enumerate(events):x['seq']=i+1
   ev.write_text(''.join(json.dumps(x)+'\n' for x in events))
   for name in ('result.json','memory-receipt.json'):
    f=z/name;md=json.loads(f.read_text());md['eventsSHA']=v.sha(ev);write(f,md)
   try:v.arm_validate(z,p,'p1')
   except ValueError:print(mode,label,'REJECTED')
   else:raise AssertionError(label)
  # Cross-arm token and full-matrix timing negative controls.
  bad=copy.deepcopy(arms);key=next(iter(bad['p1']['rows']));bad['p1']['rows'][key]['tokens']=[99]
  try:v.compare(bad)
  except ValueError:print(mode,'cross-arm-token REJECTED')
  else:raise AssertionError('token')
  if mode=='full':
   bad=copy.deepcopy(arms);key=next(k for k in bad['p1']['timings'] if k.startswith('single-'));bad['p1']['timings'][key]['median']*=1.30
   assert v.compare(bad)['verdict']=='P1_FUNCTIONAL_TIMING_GATE_FAIL';print(mode,'timing-regression REJECTED')

if __name__=='__main__':main()
