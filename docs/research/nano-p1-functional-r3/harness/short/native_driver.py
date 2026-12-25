#!/usr/bin/env python3
"""Bounded RID stdio driver, NO launch/attach/restart or privileged operation.
Only the root's reviewed exclusive maintenance wrapper may pass its owned
native experimental child with private stdin/out/err pipes. Direct CLI blocked.
No HTTP or network, no arbitrary payloads; fixed pinned corpus only.
"""
from pathlib import Path
import hashlib,json,time,threading,queue,sys,re
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def event(line):
 if not line.startswith("P1_ACTIVE_EVENT "):return None
 z={}
 for kv in line.split()[1:]:
  k,v=kv.split("=",1);require(k not in z and v,"malformed P1 event");z[k]=v
 return z
def run_owned_arm(child,arm,out,clearance,safe):
 """The caller has exclusive *candidate* PID; it owns full launch/drain/restore.
 This function only uses that child's pipes. safe() supplied by root is a
 bounded current resource/identity check that raises/fails closed. Caller must
 handle exceptions with owned-child normal drain and exact original restoration;
 this driver never signals arbitrary processes or issues unscoped STOP.
 """
 planfile=ROOT/'plan.json';p=json.loads(planfile.read_text());cfg=p['config']
 require(arm in cfg['banks'] and clearance.get('arm')==arm and clearance.get('banks')==cfg['banks'][arm],"exact arm")
 require(clearance.get('freshFunctionalUserScope') is True and clearance.get('reviewedExactCandidate') is True and clearance.get('rootExclusiveOwnedChild') is True and clearance.get('noSecondModel') is True and clearance.get('planSHA')==sha(planfile),"actual fresh root scope")
 require(isinstance(getattr(child,'pid',None),int) and child.pid==clearance.get("ownedNativePid") and child.poll() is None and all(getattr(child,k,None) is not None for k in ('stdin','stdout','stderr')),"owned live private pipe child")
 require(callable(safe),"root-owned safety callback")
 required=('absoluteWindowStartNs','absoluteWindowEndNs','restoreReserveNs','nativeStartedNs','readyLimitBytes')
 require(all(type(clearance.get(k)) is int and clearance[k]>0 for k in required),"exact root window and native budget")
 ws,we,rr,started,lim=(clearance[k] for k in required)
 identity=clearance.get('ownedNativeStartIdentity')
 require(isinstance(identity,str) and identity and ws<=started<=time.monotonic_ns()<we-rr and rr>=1_000_000_000 and 10*2**30<lim<=85*2**30,"absolute window/cold load and exact reserve")
 hard=(we-rr)/1e9
 def gate():
  phase='owned' if child.poll() is None else 'exited'
  return safe(phase,child.pid,identity)
 require(gate(),"safe admission")
 out=Path(out);require(out.is_absolute() and not out.exists(),"new private output directory")
 out.mkdir(mode=0o700);lock=threading.Lock();Q=queue.Queue(maxsize=8192);seq=0
 begin=time.monotonic();deadline=min(hard,begin+cfg['max_arm_seconds']);failure=None
 with (out/'input-receipt.json').open('x') as f:
  json.dump(dict(arm=arm,banks=cfg['banks'][arm],planSHA=sha(planfile),candidateSHA=clearance['candidateSHA'],ownedNativePid=child.pid,scope='native RID stdio only, no HTTP or new service',sourceSHA=sha(Path(__file__)),config=cfg,ownedNativeStartIdentity=identity,absoluteWindowStartNs=ws,absoluteWindowEndNs=we,restoreReserveNs=rr,nativeStartedNs=started,readyLimitBytes=lim),f,indent=2)
 with (out/'events.jsonl').open('x',buffering=1) as log:
  def record(lane,line):
   nonlocal seq
   with lock:
    seq+=1;require(seq<=cfg['max_events'],"bounded evidence");r=dict(seq=seq,host_ns=time.monotonic_ns(),lane=lane,line=line)
    log.write(json.dumps(r,separators=(',',':'))+'\n');log.flush()
   return r
  def reader(pipe,lane):
   try:
    while True:
     b=pipe.readline(1<<20)
     if not b:break
     require(isinstance(b,bytes) and b.endswith(b'\n') and len(b)<1<<20,"native line bound")
     r=record(lane,b.decode('utf-8','strict').rstrip('\r\n'));Q.put(r,timeout=1)
   except Exception as e:
    try:Q.put(dict(lane='driver_error',line=type(e).__name__),timeout=1)
    except queue.Full:pass
   finally:
    try:Q.put(dict(lane='eof',line=lane),timeout=1)
    except queue.Full:pass
  threads=[threading.Thread(target=reader,args=(getattr(child,k),k),daemon=True) for k in ('stdout','stderr')]
  for t in threads:t.start()
  live=set();done=set();slot_claims={};target=None
  def send(line,rid=None):
   nonlocal last_gate
   require(time.monotonic()<deadline and child.poll() is None,"admission before native write")
   if time.monotonic()-last_gate>=1:require(gate(),"fresh resource gate");last_gate=time.monotonic()
   # Exact fixed text commands only and no shell/external control.
   record('input',line);child.stdin.write((line+'\n').encode());child.stdin.flush()
  ready=False;info=False;last_gate=0.0;eofs=set()
  def receive(until):
   nonlocal last_gate
   while True:
    now=time.monotonic();require(now<min(deadline,until),"bounded arm/group deadline")
    if now-last_gate>=1:require(gate(),"runtime safety/identity");last_gate=now
    try:r=Q.get(timeout=min(.2,until-now,deadline-now))
    except queue.Empty:continue
    require(r['lane']!='driver_error',"reader failed")
    if r['lane']=='eof':eofs.add(r['line'])
    return r
  try:
   # Caller may pass a newly started process before READY; model load
   # counted independently/guarded by root. No commands before exact READY.
   while not ready:
    r=receive(begin+min(90,cfg['max_arm_seconds']))
    require(r['lane']!='eof',"premature native EOF")
    if r['lane']=='stdout' and r['line'].startswith('INFO '):
     l=r['line'];info=all(s in l.split() for s in ('engine=strata-nemochonk-rid-1','backend=metal','slots=4','chunk=2048','mtp=1','spec=dmtp5-independent-unverified','images=1','kv=q4_0'))
    if r['lane']=='stdout' and r['line'].startswith('READY '):
     require(info and r['line']=='READY 262144 stop multi=4',"actual four-slot READY");ready=True
    if r['lane']=='stderr':require('P1_ACTIVE_FAIL' not in r['line'] and 'P1_ALLOC_FAIL' not in r['line'],"native poison/fail")
   # Bound functional time after READY; root wrapper should also constrain cold load.
   deadline=min(hard,time.monotonic()+cfg['max_arm_seconds'])
   for g in p['groups']:
    if arm not in g['arms']:continue
    require(not live,"previous group drain")
    expect={x['rid']:x for x in g['requests']};live=set(expect);pending_proofs=set(expect);target=None
    group_until=min(deadline,time.monotonic()+cfg['max_group_seconds'])
    record('meta','GROUP '+g['label'])
    # Submit every cohort member before consuming any receipt. No extra
    # admission requests, no duplicate/retry.
    for x in g['requests']:
     ids=','.join(map(str,x['tokens']));require(hashlib.sha256(ids.encode()).hexdigest()==x['inputSHA'],"fixed corpus integrity")
     send(f"GEN {x['max_new']} rid={x['rid']} temperature={x.get('temperature','0')} seed={x['seed']} {ids}",x['rid'])
    while live or pending_proofs:
     r=receive(group_until);require(r['lane']!='eof',"unexpected native EOF")
     l=r['line']
     if r['lane']=='stderr':
      require('P1_ACTIVE_FAIL' not in l and 'P1_ALLOC_FAIL' not in l,"native poison")
      v=event(l)
      if v and 'rid' in v:
       rid=int(v['rid'])
       if v['event']=='claim':
        require(rid in expect and rid not in slot_claims,"claim identity");slot_claims[rid]=int(v['slot'])
       if v['event']=='terminal':
        require(rid in pending_proofs,"duplicate/stale terminal proof");pending_proofs.remove(rid)
       if rid in live and target is None:
        desired=(g['mode']=='stop_small' and v['event']=='small_ready' and v['phase']=='private' and int(v['pos'])+int(v['rows'])==int(v['total']) and int(v['rows'])<=16) or (g['mode']=='stop_bound' and v['event']=='bound') or (g['mode']=='stop_wait' and v['event']=='wait' and int(v['pool_busy'])==cfg['banks'][arm])
        if desired:
         target=rid;record('meta',f"STOP_TARGET rid={rid} phase={v['phase']} native_seq={v['seq']}")
         send(f"STOP {rid}",rid)
     elif r['lane']=='stdout' and l.split(' ',1)[0] in ('T','PP','DONE','ERR'):
      a=l.split();require(len(a)>=3 and a[1].isdigit(),"native RID output")
      rid=int(a[1]);require(rid in expect and rid in live,"unexpected/stale RID output")
      require(a[0]!='ERR',"native request ERR")
      if a[0]=='DONE':live.remove(rid);done.add(rid)
    require(g['mode']=='normal' or target is not None,"target waiting/bound observation not reached")
    record('meta','GROUP_DONE '+g['label'])
   # No pending requests; graceful native protocol exit of our exact child only.
   require(not live,"terminal drain")
   send('QUIT');qproof=False
   quit_deadline=min(deadline,time.monotonic()+15)
   while len(eofs)<2:
    r=receive(quit_deadline)
    if r['lane']=='stderr':
     v=event(r['line'])
     if v and v['event']=='quiescent':qproof=True
     require('P1_ACTIVE_FAIL' not in r['line'],"quiescent poison")
    if r['lane']=='stdout':require(not r['line'].startswith(('T ','PP ','DONE ','ERR ')),"late output after terminal")
   require(qproof,"missing actual quiescent proof")
   rc=child.wait(timeout=max(.01,min(5,deadline-time.monotonic())));require(rc==0 and gate() and time.monotonic()<deadline,"owned child clean drain or final safety");record('meta','CHILD_EXIT rc=0')
  except Exception as e:
   failure=type(e).__name__+': '+str(e);record('meta','FAIL '+failure)
   # Root wrapper owns stop/drain/restore; do not send a second STOP or retry.
   raise
  finally:
   if failure is None:
    record('meta','COMPLETE')
  for t in threads:t.join(timeout=1)
 result=dict(arm=arm,rc=0,eventsSHA=sha(out/'events.jsonl'),inputSHA=sha(out/'input-receipt.json'),doneCount=len(done),scope='actual native function only; separate validator; no full context/vision/H3 claim')
 with (out/'result.json').open('x') as f:json.dump(result,f,indent=2)
 return result
if __name__=='__main__':
 print('BLOCKED: root reviewed wrapper must provide its own native child pipes and approved scope',file=sys.stderr);sys.exit(2)
