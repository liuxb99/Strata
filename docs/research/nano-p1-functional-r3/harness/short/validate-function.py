#!/usr/bin/env python3
"""Strict offline native P4/P2/P1/P4 functional proof; no engine/network."""
import pathlib,sys,json,hashlib,math,statistics,collections,re
ROOT=pathlib.Path(__file__).resolve().parent
def need(b,m):
 if not b:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strict(s):
 def u(pairs):
  d={}
  for k,v in pairs:need(k not in d,'duplicate JSON field');d[k]=v
  return d
 return json.loads(s,object_pairs_hook=u)
def kv(line):
 z={}
 for i in line.split()[1:]:
  k,v=i.split('=',1);need(k and v and k not in z,'malformed/duplicate native field');z[k]=v
 return z
def n(z,k):return int(z[k])
def fl(s):
 v=float(s);need(math.isfinite(v) and v>=0,'nonfinite/negative native timing');return v
def p95(a):
 need(len(a)>=20,'P95 sample coverage >=20');return sorted(a)[math.ceil(.95*len(a))-1]
def input_line(r):
 s=','.join(map(str,r['tokens']));need(hashlib.sha256(s.encode()).hexdigest()==r['inputSHA'],'plan input SHA')
 return f"GEN {r['max_new']} rid={r['rid']} temperature={r.get('temperature','0')} seed={r['seed']} {s}"
def lease_validate(events,requests,banks,groups,stop_targets):
 active={};generation={};waiting={};loans={};bankids={};tickets=set();stops={};done=set();progress={r:0 for r in requests};final_stopped=set();hist=collections.defaultdict(list)
 max_registered=0;max_busy=0;groupmax=collections.defaultdict(int);prevseq=0;prevns=0;qui=False
 for e in events:
  kind=e['event'];seq=n(e,'seq');tn=n(e,'mono_ns')
  need(not qui and seq==prevseq+1 and tn>=prevns> -1 and tn>0 and seq<=8192,'native bounded sequence/clock');prevseq=seq;prevns=tn
  need(e['registry_ok']=='1','native actual registry proof')
  if kind=='quiescent':
   need(e['phase']=='private' and not active and not waiting and not loans and 'rid' not in e,'actual global quiescence')
   qui=True
  else:
   slot,rid,g,ch,bank,cap=(n(e,k) for k in ('slot','rid','gen','chunk','bank','cap'))
   need(slot in range(4) and rid in requests and g>0 and cap in (16,2048),'native per-request identity')
   if bank>=0:
    bid=n(e,'bank_id');need(bank<banks and bid>0 and (bank not in bankids or bid==bankids[bank]) and all(bid!=v for k,v in bankids.items() if k!=bank),'stable distinct actual bank object')
    bankids[bank]=bid
   else:need(bank==-1 and 'bank_id' not in e,'private/no bank')
   hist[rid].append(e)
   if kind=='claim':
    need(slot not in active and rid not in done and rid not in active.values() and ch==0 and bank==-1 and cap==16 and e['phase']=='private' and g>generation.get(slot,0),'fresh slot RID/generation')
    active[slot]=rid;generation[slot]=g
   else:
    need(active.get(slot)==rid and generation[slot]==g,'retired/foreign slot generation')
    ticket=(slot,rid,g,ch)
    own=next((k for k,v in loans.items() if v['ticket'][0]==slot),None)
    wr=waiting.get(slot)
    def shape():
     pos,rows,total,first,spec,img=(n(e,k) for k in ('pos','rows','total','first_cell','spec','image'))
     need(total==requests[rid]['n'] and 0<=first<total and spec==int(requests[rid].get('temperature','0')=='0') and img==0 and 0<rows<=2048 and pos>=0 and pos+rows<=total,'actual text/DMTP chunk shape')
     return pos,rows,total,first
    if rid in stops and kind in ('small_ready','wait','acquire','bound'):raise ValueError('new chunk after STOP')
    if kind=='small_ready':
     p,t,N,F=shape()
     need(ch==0 and bank==-1 and cap==16 and e['phase']=='private' and own is None and wr is None and t<=16 and p==progress[rid] and t==min(2048,N-p),'actual <=T16 private bank')
     progress[rid]+=t
    elif kind=='wait':
     p,t,N,F=shape()
     need(ch>0 and ch not in tickets and bank==-1 and cap==16 and e['phase']=='waiting' and own is None and wr is None and t>16 and p==progress[rid] and t==min(2048,N-p),'fresh large waiter')
     tickets.add(ch);waiting[slot]=dict(ticket=ticket,shape=(p,t,N,F),seq=seq)
    elif kind=='acquire':
     z=shape()
     need(wr is not None and wr['ticket']==ticket and wr['shape']==z and wr['seq']==min(v['seq'] for v in waiting.values()) and own is None and bank>=0 and bank not in loans and cap==16 and e['phase']=='reserved','oldest exact waiter acquire')
     del waiting[slot];loans[bank]=dict(ticket=ticket,shape=z,phase='reserved',stages=[])
    elif kind=='bound':
     z=shape()
     need(own==bank and loans[bank]['ticket']==ticket and loans[bank]['shape']==z and loans[bank]['phase']=='reserved' and cap==2048 and e['phase']=='bound','actual full bank bind')
     loans[bank]['phase']='bound'
    elif kind=='stage':
     need(own==bank and loans[bank]['ticket']==ticket and loans[bank]['phase']=='bound' and cap==2048 and e['phase']=='bound' and e['fence']=='complete','bound completed CB only')
     p,t,N,F=loans[bank]['shape'];sta=shape()
     need(sta[2:]==(N,F),'stage original shape scope')
     last=p+t==N;end=p+t-(1 if last else 0);tail=max(p,F);enabled=requests[rid].get('temperature','0')=='0';tnr=max(0,end-tail) if enabled else 0
     expected=[('Main',p,t,0,False)]
     if tnr:expected.append(('MtpTail',tail,tnr,(tail-p)*3072*4,True))
     if last and enabled:expected.append(('FinalCopy',p+t-1,1,(t-1)*3072*4,False))
     seen=loans[bank]['stages'];need(len(seen)<len(expected),'extra stage')
     s,sp,sr,off,hasidsm=expected[len(seen)]
     cb,src,dst,idsm=(n(e,k) for k in ('cb','src','dst','idsm'))
     need(e['stage']==s and sta[:2]==(sp,sr) and n(e,'src_off')==off and n(e,'dst_off')==0 and cb>0 and cb not in [n(x,'cb') for x in seen] and src>0 and dst>=0 and ((idsm>0)==hasidsm),'independent stage order, offsets and operand/fence identity')
     if s=='Main':need((dst>0)==(enabled and (end>F or last)),'actual HFINP save scope')
     else:need(src==n(seen[0],'dst') and dst>0 and dst!=src,'actual same HFINP source')
     seen.append(e)
    elif kind=='release':
     z=shape()
     need(own==bank and loans[bank]['ticket']==ticket and loans[bank]['shape']==z and loans[bank]['phase']=='bound' and cap==16 and e['phase']=='private','actual return same bank after restore')
     p,t,N,F=z;last=p+t==N;end=p+t-(1 if last else 0);need(len(loans[bank]['stages'])==1+(int(end>max(p,F))+int(last) if requests[rid].get('temperature','0')=='0' else 0),'all original main/MTP/copy fences before release')
     del loans[bank];progress[rid]+=t
    elif kind=='stop_seen':
     need(rid in stop_targets and rid not in stops,'only scoped expected STOP')
     expected_phase,trigger=stop_targets[rid];need(seq>trigger and e['phase']==expected_phase,'actual STOP processed in target phase')
     te=next(x for x in hist[rid] if n(x,'seq')==trigger)
     shape_fields=('pos','rows','total','first_cell','spec','image')
     need(all(te[k]==e[k] for k in ('rid','gen','chunk','bank')) and (expected_phase!='waiting' or n(te,'pool_busy')==banks),'exact target ticket and saturation')
     if expected_phase=='private':need(all(k not in e for k in shape_fields),'no fabricated dispatcher private shape')
     else:need(all(te[k]==e[k] for k in shape_fields),'exact native STOP shape')
     if expected_phase=='waiting':
      need(wr and wr['ticket']==ticket and wr['shape']==shape() and bank==-1 and cap==16,'actual waiting STOP')
     elif expected_phase=='private':
      need(te['event']=='small_ready' and bank==-1 and cap==16 and ch==0 and own is None and wr is None and n(te,'rows')<=16 and n(te,'pos')+n(te,'rows')==n(te,'total'),'actual final private STOP after small readiness')
     elif expected_phase=='bound':
      need(own==bank and loans[bank]['ticket']==ticket and loans[bank]['shape']==shape() and cap==2048 and loans[bank]['phase']=='bound','actual bound STOP')
     else:raise ValueError('unsupported target phase')
     stops[rid]=dict(e,**{k:te[k] for k in shape_fields}) if expected_phase=='private' else e
    elif kind=='wait_cancel':
     need(rid in stops and stops[rid]['phase']=='waiting' and wr and wr['ticket']==ticket and wr['shape']==shape() and own is None and bank==-1 and cap==16 and e['phase']=='private','remove exact waiting ticket')
     del waiting[slot]
    elif kind=='final_stop':
     stop=stops.get(rid);need(stop and stop['phase'] in ('bound','private') and rid not in final_stopped and cap==16 and bank==-1 and ch==0 and e['phase']=='private' and own is None and wr is None and shape()==tuple(n(stop,k) for k in ('pos','rows','total','first_cell')) and progress[rid]==requests[rid]['n'],'actual final-bound STOP fenced/private receipt')
     if stop['phase']=='private':need(n(e,'private_cb')>0 and e['private_fence']=='complete','actual short private completed CB and cleared alias')
     else:need('private_cb' not in e and 'private_fence' not in e,'long receipt must not claim private CB')
     final_stopped.add(rid)
    elif kind=='terminal':
     need(own is None and wr is None and ch==0 and bank==-1 and cap==16 and e['phase']=='private','terminal restored/registry released')
     del active[slot];done.add(rid)
     if rid not in stop_targets:need(progress[rid]==requests[rid]['n'],'full original prefill chunk coverage')
     else:
      stop=stops.get(rid);need(stop is not None,'target no actual STOP receipt')
      after=[x for x in hist[rid] if n(x,'seq')>n(stop,'seq')]
      if stop['phase']=='waiting':need(sum(x['event']=='wait_cancel' for x in after)==1 and not any(x['event'] in ('acquire','bound') and x.get('chunk')==stop['chunk'] for x in after),'waiting cancellation never acquires bank')
      elif stop['phase']=='private':
       need(rid in final_stopped and not any(x['event'] in ('wait','acquire','bound','release','stage') for x in hist[rid]),'short STOP must never borrow and must prove final private fence')
      else:
       need(sum(x['event']=='release' and x.get('chunk')==stop['chunk'] and x.get('bank')==stop['bank'] for x in after)==1,'bound cancellation restores exact loan after completed fences')
       if n(stop,'pos')+n(stop,'rows')==n(stop,'total'):need(rid in final_stopped,'final-bound STOP must clear final token/cache before terminal')
       else:need(rid not in final_stopped,'non-final STOP receipt')
    else:raise ValueError('unknown P1 active event '+kind)
  need(n(e,'pool_busy')==len(loans) and n(e,'waiters')==len(waiting) and n(e,'registered')==len(active) and len(loans)<=banks,'native independent ownership/count reconciliation')
  max_registered=max(max_registered,len(active));max_busy=max(max_busy,len(loans))
  for rid in active.values():
   label=groups[rid];groupmax[label]=max(groupmax[label],sum(groups[v]==label for v in active.values()))
 need(qui and done==set(requests) and set(stops)==set(stop_targets) and not active and not waiting and not loans and max_registered==4 and max_busy<=banks,'global terminal/bounded bank proof')
 # P4/P2/P1 capacity available and exercised at least once by long requests.
 need(max_busy==banks and set(bankids)==set(range(banks)),'all intended banks actually used')
 return dict(events=prevseq,maxRegistered=max_registered,maxBanks=max_busy,groupMax=groupmax,bankCount=len(bankids),claim_slot={rid:n(v[0],'slot') for rid,v in hist.items()})
def arm_validate(d,plan,arm):
 e= d/'events.jsonl';res=strict((d/'result.json').read_text());inp=strict((d/'input-receipt.json').read_text());banks=plan['config']['banks'][arm]
 need(res['arm']==inp['arm']==arm and inp['banks']==banks and res['rc']==0 and res['eventsSHA']==sha(e) and res['inputSHA']==sha(d/'input-receipt.json') and inp['planSHA']==sha(ROOT/'plan.json') and inp['config']==plan['config'],'arm identity/config/pinned raw')
 need(re.fullmatch('[a-f0-9]{64}',inp['candidateSHA']) and inp['sourceSHA']==sha(ROOT/'native_driver.py'),'exact candidate/driver identity')
 rules=[g for g in plan['groups'] if arm in g['arms']];req={r['rid']:r for g in rules for r in g['requests']};groups={r['rid']:g['label'] for g in rules for r in g['requests']}
 bylabel={g['label']:g for g in rules};expect_groups=[g['label'] for g in rules]
 rows={rid:dict(tokens=[],pp=[],send=None,ttft=None,done=None,key=r['key'],n=r['n']) for rid,r in req.items()}
 events=[];meta_groups=[];completed=[];targets={};seen_input=[];stop_sent=set();quit=False;ready=False;info=False;final=False;lastt=0;seq=0;group=None;ready_bytes=None;ready_reserved=None;ready_limit=None;child_exit_ns=None;ready_ns=None
 for raw in e.read_text().splitlines():
  z=strict(raw);seq+=1;ht=z['host_ns'];need(z['seq']==seq and seq<=plan['config']['max_events'] and isinstance(ht,int) and ht>=lastt> -1 and ht>0 and not final,'driver event ordering');lastt=ht;l=z['line'];lane=z['lane']
  if lane=='meta':
   if l.startswith('GROUP '):
    label=l.split(' ',1)[1];need(ready and group is None and len(meta_groups)<len(expect_groups) and label==expect_groups[len(meta_groups)],'exact group order');group=label;meta_groups.append(label)
   elif l.startswith('GROUP_DONE '):
    label=l.split(' ',1)[1];need(group==label and all(rows[r['rid']]['done'] is not None for r in bylabel[label]['requests']),'group complete');completed.append(label);group=None
   elif l.startswith('STOP_TARGET '):
    t=kv(l);rid=n(t,'rid');phase=t['phase'];ns=n(t,'native_seq');need(group is not None and rid in req and groups[rid]==group and rid not in targets and phase=={'stop_wait':'waiting','stop_bound':'bound','stop_small':'private'}.get(bylabel[group]['mode']) and bylabel[group]['mode']!='normal','scoped target selection')
    need(any(n(v,'seq')==ns and n(v,'rid')==rid and v['event']=={'waiting':'wait','bound':'bound','private':'small_ready'}[phase] for v in events if 'rid' in v),'actual target trigger receipt')
    targets[rid]=(phase,ns)
   elif l=='CHILD_EXIT rc=0':need(quit and child_exit_ns is None,'actual owned child exit');child_exit_ns=ht
   elif l=='COMPLETE':need(group is None and quit and completed==expect_groups and child_exit_ns is not None,'driver completion');final=True
   else:raise ValueError('driver fail/unknown meta '+l)
  elif lane=='input':
   if l.startswith('GEN '):
    a=l.split();rid=int(a[2].split('=')[1]);need(group is not None and rid in req and groups[rid]==group and rows[rid]['send'] is None and l==input_line(req[rid]),'exact controlled prompt')
    rows[rid]['send']=ht;seen_input.append(rid)
   elif l.startswith('STOP '):
    rid=int(l.split()[1]);need(rid in targets and rid not in stop_sent and groups[rid]==group and l==f'STOP {rid}','only exact scoped STOP');stop_sent.add(rid)
   elif l=='QUIT':need(group is None and completed==expect_groups and not quit,'graceful owned child exit');quit=True
   else:raise ValueError('unknown driver input')
  elif lane=='stderr':
   need('P1_ACTIVE_FAIL' not in l and 'P1_ALLOC_FAIL' not in l,'native fail')
   if l.startswith('P1_ACTIVE_EVENT '):events.append(kv(l))
   if l.startswith('native_multi_ready_gate '):
    g=kv(l);need(ready_bytes is None and g['allowed']=='1','unique actual native memory ready gate');ready_bytes=n(g,'actual');ready_reserved=n(g,'reserve_including_vision');ready_limit=n(g,'limit');need(ready_reserved==10*2**30 and ready_limit==inp['readyLimitBytes'] and ready_limit<=85*2**30 and 0<ready_bytes<=ready_limit-ready_reserved,'native cap')
  elif lane=='stdout':
   a=l.split()
   if l.startswith('INFO '):
    info=all(s in a for s in ('engine=strata-nemochonk-rid-1','backend=metal','slots=4','chunk=2048','mtp=1','spec=dmtp5-independent-unverified','images=1','kv=q4_0'))
   elif l.startswith('READY '):need(not ready and info and l=='READY 262144 stop multi=4','actual native READY');ready=True;ready_ns=ht
   elif a and a[0] in ('T','PP','ERR','DONE'):
    need(a[0]!='ERR' and ready and not quit and len(a)>=3 and a[1].isdigit(),'native error/malformed')
    rid=int(a[1]);need(rid in req and rows[rid]['send'] is not None and rows[rid]['done'] is None and groups[rid]==group,'request identity/late output')
    x=rows[rid];rr=req[rid]
    if a[0]=='T':
     need(len(a)==3 and a[2].isdigit() and 0<=int(a[2])<262144 and len(x['tokens'])<rr['max_new'],'token identity/length')
     if x['ttft'] is None:x['ttft']=(ht-x['send'])/1e6;need(x['ttft']>0,'TTFT actual monotonic')
     x['tokens'].append(int(a[2]))
    elif a[0]=='PP':
     need(len(a)==6,'progress field count');pos,total=map(int,a[2:4]);need(0<pos<=total==rr['n'] and (not x['pp'] or pos>x['pp'][-1]),'prefill progress extent');fl(a[4]);fl(a[5]);x['pp'].append(pos)
    else:
     need(len(a)==10,'DONE field count');made,N=map(int,a[2:4]);pm,dm=map(fl,a[4:6]);finish=a[6];accepted,drafted,reused=map(int,a[7:10])
     need(made==len(x['tokens']) and N==rr['n'] and 0<=accepted<=drafted and reused==0,'native actual token/DMTP/reuse receipt')
     x['done']=dict(made=made,n=N,promptMs=pm,decodeMs=dm,finish=finish,accepted=accepted,drafted=drafted,reused=reused,elapsedMs=(ht-x['send'])/1e6)
  else:raise ValueError('unexpected driver lane')
 need(final and ready and quit and meta_groups==completed==expect_groups and seen_input==[r['rid'] for g in rules for r in g['requests']] and res['doneCount']==len(req) and ready_bytes is not None and all(x['done'] is not None for x in rows.values()) and stop_sent==set(targets),'full arm coverage')
 lease=lease_validate(events,req,banks,groups,targets)
 timings=collections.defaultdict(list);accepted=drafted=0
 for g in rules:
  ids=[r['rid'] for r in g['requests']];selected=[rid for rid in ids if rid in targets]
  need(len(selected)==int(g['mode']!='normal'),'one exact target per cancellation cohort')
  if len(ids)==4:need(lease['groupMax'][g['label']]==4,'actual four overlapping native leases per cohort; not queue only')
  for rid in ids:
   x=rows[rid];r=req[rid]
   if rid in targets:need(x['done']['finish']=='stopped' and x['done']['made']==0 and x['tokens']==[] and x['done']['accepted']==x['done']['drafted']==0,'native targeted STOP zero decode terminal')
   else:need(x['done']['finish'] in ('length','stop') and x['tokens'] and x['ttft'] is not None and x['pp'] and x['pp'][-1]==r['n'],'normal full prefill/token output')
   accepted+=x['done']['accepted'];drafted+=x['done']['drafted']
   if g['scenario']:timings[g['scenario']].append(x['ttft'])
 # Cancellation targets may differ by scheduling: compare normal peers and
 # any cancelled prefix to this arm's own exact normal four-request reference.
 bykey={r['key']:rows[rid] for rid,r in req.items()};keyrid={r['key']:rid for rid,r in req.items()}
 for rid,r in req.items():
  if r.get('replay_of'):
   prior=keyrid[r['replay_of']];need(prior in targets and lease['claim_slot'][prior]==lease['claim_slot'][rid] and rows[prior]['done']['made']==0 and rows[rid]['done']['reused']==0,'actual same-slot replay with invalidated cache')
  if r['reference_key']:
   ref=bykey[r['reference_key']];cur=rows[rid]
   if rid in targets:need(cur['tokens']==[] and cur['done']['made']==0,'cancelled before decode')
   else:need(cur['tokens']==ref['tokens'] and all(cur['done'][f]==ref['done'][f] for f in ('made','n','finish','accepted','drafted','reused')),'no cross-RID/cancel contamination in normal peers')
 need(drafted>0,'actual DMTP draft evidence')
 for k,v in timings.items():need(len(v)==(5 if k.startswith('single-') else 20),'timing sample coverage')
 # Actual root-owned OS samples are separate; absent records do NOT become
 # physical/free/reclaim PASS. Require during + ready before performance decision.
 mem=d/'memory.jsonl';mr=strict((d/'memory-receipt.json').read_text())
 need(mr['arm']==arm and mr['candidateSHA']==inp['candidateSHA'] and mr['eventsSHA']==sha(e) and mr['memorySHA']==sha(mem) and mr['ownedNativePid']==inp['ownedNativePid'],'root-owned OS sample scope/pins')
 ms=[strict(x) for x in mem.read_text().splitlines()]
 ws,we,rr,started,lim=(inp[k] for k in ('absoluteWindowStartNs','absoluteWindowEndNs','restoreReserveNs','nativeStartedNs','readyLimitBytes'))
 identity=inp['ownedNativeStartIdentity']
 need(isinstance(identity,str) and identity and all(type(x) is int and x>0 for x in (ws,we,rr,started,lim,ready_ns,child_exit_ns)),'root immutable start/window')
 need(ws<=started<=ready_ns<=child_exit_ns<=we-rr<we and rr>=1_000_000_000 and child_exit_ns-ready_ns<=plan['config']['max_arm_seconds']*10**9,'absolute cold/ready/exit bounds')
 need(all(mr[k]==inp[k] for k in ('ownedNativeStartIdentity','absoluteWindowStartNs','absoluteWindowEndNs','restoreReserveNs','nativeStartedNs','readyLimitBytes')),'root pin match')
 need(mr['nativeExitedNs']==child_exit_ns and child_exit_ns<=mr['productionRestoredNs']<=we and mr['productionHealthy'] is True and mr['productionIdentityBefore']==mr['productionIdentityAfter'] and isinstance(mr['productionIdentityBefore'],str) and mr['productionIdentityBefore'],'actual restored production configuration identity/health')
 need(mr['telemetrySource']=='root-native-os' and mr['candidateReaped'] is True and mr['exclusiveOwnedChild'] is True and mr['noSecondModel'] is True,'root actual telemetry and clean reap')
 need(mr['passive8080Vacant'] is True and ws<=mr['passive8080VacantNs']<=started and mr['passive8080EvidenceSHA'] and mr['candidateBinarySHA']==inp['candidateSHA'],'passive 8080 vacancy before candidate/bootstrap and exact candidate')
 for suffix in ('Before','After'):
  pin=mr['productionPin'+suffix]
  need(all(re.fullmatch('[a-f0-9]{64}',pin[k]) for k in ('profileSHA','plistSHA','binarySHA','argvSHA')) and pin['label'] and isinstance(pin['ancestry'],list) and pin['ancestry'] and all(isinstance(x,str) and x for x in pin['ancestry']),'exact production configuration pin')
 need(mr['productionPinBefore']==mr['productionPinAfter'] and mr['rootEvidenceSHA'] and re.fullmatch('[a-f0-9]{64}',mr['rootEvidenceSHA']),'production exact original pin and independent root evidence')
 need(mr['rootEvidenceSHA']==sha(d/'root-evidence.txt'),'immutable independent root evidence file')
 last=0
 for m in ms:
  ts=m['mono_ns'];phase=m['phase'];need(type(ts) is int and ts>last and ws<=ts<=we,'actual monotonic sample scope');last=ts
  if phase in ('cold','ready','during'):need(started<=ts<=child_exit_ns and m['ownedNativePid']==inp['ownedNativePid'] and m['ownedNativeStartIdentity']==identity and m['processState']=='owned','actual owned candidate sample identity')
  elif phase=='after':need(ts>=child_exit_ns and m['ownedNativePid']==inp['ownedNativePid'] and m['ownedNativeStartIdentity']==identity and m['processState']=='exited' and m['footprintBytes']==0,'actual candidate exited telemetry')
  elif phase=='restored':need(ts>=mr['productionRestoredNs'] and m['processState']=='production' and m['productionIdentity']==mr['productionIdentityAfter'],'actual restored sample')
  else:raise ValueError('unexpected telemetry phase')
 need(ms[0]['phase']=='cold' and ms[-1]['phase']=='restored' and any(m['phase']=='cold' and m['mono_ns']<=ready_ns for m in ms) and any(m['phase']=='ready' and m['mono_ns']>=ready_ns for m in ms) and any(m['phase']=='during' and ready_ns<=m['mono_ns']<=child_exit_ns for m in ms),'actual cold/ready/during/restored coverage')
 need(len(ms)>=3 and {'ready','during','after'}<=set(m['phase'] for m in ms),'resource samples required')
 sw=ms[0]['swapout'];need(all(m['pressure']==1 and m['swapout']==sw and m['freeBytes']>=2*2**30 for m in ms),'resource gate/no swapout increase')
 # Raw classification fields are reported independently, never summed to infer exact physical reclaim.
 fields=('freeBytes','fileBackedBytes','wiredBytes','anonymousBytes','compressedPhysicalBytes','compressedLogicalBytes','swapUsedBytes','footprintBytes')
 for m in ms:need(all(isinstance(m.get(f),int) and m[f]>=0 for f in fields),'missing native OS classification')
 return dict(arm=arm,banks=banks,rows=bykey,targets=[req[r]['key'] for r in targets],lease=lease,timings={k:dict(n=len(v),median=statistics.median(v),p95=(p95(v) if len(v)>=20 else None),samples=v) for k,v in timings.items()},dmpt=dict(accepted=accepted,drafted=drafted),memory=dict(nativeReadyMetalBytes=ready_bytes,nativeReserve=ready_reserved,nativeLimit=ready_limit,osSampleCount=len(ms),minFreeBytes=min(m['freeBytes'] for m in ms),maxFootprint=max(m['footprintBytes'] for m in ms),swapoutDelta=0,ready=[m for m in ms if m['phase']=='ready'],physicalReclaim='NOT_VERIFIED'),candidateSHA=inp['candidateSHA'])
def compare(arms):
 need(set(arms)=={'p4a','p2','p1','p4b'} and len({v['candidateSHA'] for v in arms.values()})==1,'same exact native candidate four arms')
 base=arms['p4a'];common=[k for k in base['rows'] if not k.startswith(('stop-bound:','stop-wait:')) and not k.endswith('-final-stop')]
 for a in ('p2','p1','p4b'):
  for k in common:
   x,y=base['rows'][k],arms[a]['rows'][k]
   need(x['tokens']==y['tokens'] and all(x['done'][f]==y['done'][f] for f in ('made','n','finish','accepted','drafted','reused')),'per-request token/DMTP/finish drift '+a+' '+k)
 timing={}
 for key,t in base['timings'].items():
  metric='median' if key.startswith('single-') else 'p95';threshold=.05 if metric=='median' else .20
  a=base['timings'][key][metric];b=arms['p4b']['timings'][key][metric];need(a>0 and b>0,'positive timing')
  stable=max(a,b)/min(a,b)-1<=threshold
  # Conservative reference: faster of the two bracketing baselines, not
  # a pooled slow median that could hide drift.
  bound=min(a,b)*(1+threshold)
  timing[key]=dict(metric=metric,n=t['n'],p4a=a,p4b=b,baselineStable=stable,limit=bound,p2=arms['p2']['timings'][key][metric],p1=arms['p1']['timings'][key][metric],p2Pass=stable and arms['p2']['timings'][key][metric]<=bound,p1Pass=stable and arms['p1']['timings'][key][metric]<=bound)
 per={a:dict(tokensExact=True,lease=arms[a]['lease'],cancellationTargets=arms[a]['targets'],dmpt=arms[a]['dmpt'],memory=arms[a]['memory']) for a in arms}
 need(not timing,'short gate must not produce performance PASS');passed=True
 return dict(verdict='P1_NATIVE_FUNCTIONAL_ONLY_PASS' if passed else 'P1_FUNCTIONAL_TIMING_GATE_FAIL',timings='NOT_VERIFIED_full_matrix_required',arms=per,scope='bounded native RID text; 4×256K configured but not filled; no Vision/H3/HTTP/server/long-context or production deployment claim')
if __name__=='__main__':
 try:
  need(len(sys.argv)==5,'usage P4a P2 P1 P4b directories');p=strict((ROOT/'plan.json').read_text())
  results={a:arm_validate(pathlib.Path(d),p,a) for a,d in zip(('p4a','p2','p1','p4b'),sys.argv[1:])}
  r=compare(results);print(json.dumps(r,indent=2));sys.exit(0 if r['verdict'].endswith('_PASS') else 2)
 except (ValueError,KeyError,TypeError,OSError,ZeroDivisionError) as exc:print(json.dumps(dict(verdict='REJECTED',reason=str(exc))));sys.exit(2)
