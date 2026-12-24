#!/usr/bin/env python3
"""E2 diagnostic profile only. Keep existing numerical/serving gate untouched."""
import argparse,collections,hashlib,json,math,pathlib,re,sys
CAND_SOURCE='c55db3550667396df8696e7bf06d07d56de16cf5'
CAND_BIN='409d69494cbfdde48b4f56d44151f4baaa3d03847b86cc049985e5d39d04d712'
CAND_MSL='d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372'
OLD_SOURCE='9d9acf587ead1db7f814397f8b83ea45df74252d'
OLD_BIN='46f5c539c3c7322fa3bb70cb3280f2bbe77b4c44d3fd4aeff25382fb4d6eb8e3'
OLD_LIB='3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba'
MODEL='2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c'
HEX=re.compile(r'^[a-f0-9]{64}$')
def req(b,m):
 if not b:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p,prefix):
 out=[]
 for l in p.read_text().splitlines():
  if l.startswith(prefix+' '):
   f={}
   for token in l.split()[1:]:
    req('=' in token,'malformed field '+prefix);k,v=token.split('=',1);req(k and k not in f and v,'duplicate/empty field '+prefix+' '+k);f[k]=v
   out.append(f)
 return out
def one(q,label):req(len(q)==1,'unique '+label);return q[0]
def integer(f,k):return int(f[k])
def finite(f,k):
 n=float(f[k]);req(math.isfinite(n),'nonfinite '+k);return n
def strict_json(buf):
 def unique(pairs):
  out={}
  for k,v in pairs:req(k not in out,'duplicate JSON key '+k);out[k]=v
  return out
 return json.loads(buf,object_pairs_hook=unique)
def raw(d,legacy,mode,arm):
 so,se=d/'stdout.log',d/'stderr.log';result=strict_json((d/'result.json').read_text())
 receipt=strict_json((d/'input-receipt.json').read_text())
 req(result['code']==0 and result.get('signal') is None and result.get('stopped') is None,'nonzero/aborted raw child')
 req(sha(so)==result['stdoutSHA'] and sha(se)==result['stderrSHA'],'raw receipt SHA mismatch')
 pins=(OLD_SOURCE,OLD_BIN,OLD_LIB) if legacy else (CAND_SOURCE,CAND_BIN,CAND_MSL)
 req((receipt['sourceSHA'],receipt['binarySHA'],receipt['metallibSHA'])==pins and receipt['modelSHA']==MODEL and receipt['mode']==mode and receipt['arm']==arm and receipt['ctx']==4096 and receipt['maxT']==8 and receipt['kv']=='q4_0','input pin/mode/scope mismatch')
 if not legacy:req(receipt.get('libraryKind')=='runtime','expected exact runtime MSL')
 os=[strict_json(x) for x in (d/'samples.jsonl').read_text().splitlines()]
 req(len(os)>=2 and os[0]['freeBytes']>=40*2**30 and all(x['pressure']==1 and x['swapout']==os[0]['swapout'] and x['freeBytes']>=8*2**30 for x in os),'OS safety data invalid')
 return so,se,receipt,result,dict(samples=len(os),minFreeGiB=min(x['freeBytes'] for x in os)/2**30,swapoutDelta=os[-1]['swapout']-os[0]['swapout'])
def family(n):
 if n.startswith('nc_multi_gemv'):return 'multi_projection'
 if n.startswith('nc_gemv'):return 'single_projection_includes_head'
 if n.startswith('nc_moe_fused') or n.startswith('nc_expert'):return 'expert_routed_and_shared'
 if n.startswith('nc_route'):return 'router'
 if n.startswith('nc_up_combine'):return 'router_combine'
 if n.startswith('nc_gdp'):return 'gdp_state'
 if n.startswith('nc_dsa') or n.startswith('nc_q4_dsa'):return 'dsa_state'
 if n in ('nc_write_read','nc_read_rms2'):return 'norm_residual'
 return 'other'
def parse_fp(so,mode):
 I=1 if mode=='stage-profile' else 200
 reps={0} if I==1 else {0,199}
 seq={};fp={};row={};par={}
 for x in lines(so,'X0_SEQ_FINGERPRINT'):
  k=integer(x,'row');req(k not in seq and HEX.fullmatch(x['logits_sha256']) and HEX.fullmatch(x['argmax_sha256']),'seq invalid')
  seq[k]=(x['logits_sha256'],x['argmax_sha256'])
 req(set(seq)==set(range(8)),'missing seq')
 for x in lines(so,'X0_FINGERPRINT'):
  k=(integer(x,'t'),integer(x,'rep'));req(k not in fp and HEX.fullmatch(x['logits_sha256']) and HEX.fullmatch(x['argmax_sha256']),'fp invalid')
  fp[k]=(x['logits_sha256'],x['argmax_sha256'])
 req(set(fp)=={(t,r) for t in range(1,9) for r in reps},'fp coverage')
 for x in lines(so,'X0_ROW_FINGERPRINT'):
  t,r,i=integer(x,'t'),integer(x,'rep'),integer(x,'row');k=(t,r,i)
  req(k not in row and i in seq and HEX.fullmatch(x['logits_sha256']) and HEX.fullmatch(x['argmax_sha256']) and
      (x['ref_logits_sha256'],x['ref_argmax_sha256'])==seq[i],'row/ref invalid')
  bits=integer(x,'bit_diffs');nf=integer(x,'nonfinite');ma=finite(x,'max_abs')
  req(0<=bits<=262144 and nf==0 and ma>=0 and (bits==0)==(x['logits_sha256']==seq[i][0]) and x['argmax_sha256']==seq[i][1],'row integrity/argmax failure')
  row[k]=(x['logits_sha256'],x['argmax_sha256'],bits,ma)
 req(set(row)=={(t,r,i) for t in range(1,9) for r in reps for i in range(t)},'row coverage')
 for x in lines(so,'X0_PARITY'):
  t,r=integer(x,'t'),integer(x,'rep');k=(t,r)
  req(k not in par and integer(x,'repeat_equal')==1 and integer(x,'argmax_diffs')==0 and integer(x,'nonfinite')==0,'parity record invalid')
  rr=[row[t,r,i] for i in range(t)]
  req(sum(v[2] for v in rr)==integer(x,'bit_diffs') and abs(max(v[3] for v in rr)-finite(x,'max_abs'))<1e-10,'row aggregate mismatch')
  par[k]=(integer(x,'bit_diffs'),finite(x,'max_abs'))
 req(set(par)==set(fp),'parity coverage')
 if I==200:
  req(all(fp[t,0]==fp[t,199] and all(row[t,0,i]==row[t,199,i] for i in range(t)) for t in range(1,9)),'prior repeat mismatch')
 return seq,fp,row,par
def profile(d,legacy,prior):
 arm='off' if legacy else 'on';so,se,receipt,result,os=raw(d,legacy,'stage-profile',arm)
 m=one(lines(so,'X0_META'),'meta')
 req(m['mode']=='stage-profile' and integer(m,'max_t')==8 and integer(m,'iters')==1 and integer(m,'warmup')==4 and integer(m,'prefix')==8 and integer(m,'ctx')==4096 and integer(m,'xsv_nt8')==int(not legacy),'profile meta mismatch')
 req(not lines(so,'RID_GPU') and not lines(se,'X0_SAMPLE'),'mixed stdout/stderr')
 samples=lines(so,'X0_SAMPLE');gpu=lines(se,'RID_GPU');req(len(samples)==len(gpu)==8,'profile pair coverage')
 g={x['rid']:x for x in gpu};req(len(g)==8,'duplicate GPU ids')
 p={integer(x,'t'):x for x in samples};req(set(p)==set(range(1,9)) and len({x['rid'] for x in samples})==8,'duplicate T/RID')
 per=collections.defaultdict(dict)
 for x in lines(so,'X0_KERNEL'):
  t=integer(x,'t');n=x['name'];calls=integer(x,'calls');ms=finite(x,'total_ms')
  req(t in p and n not in per[t] and calls>0 and ms>0,'invalid stage kernel')
  per[t][n]=(calls,ms)
 expected={t:(369 if not legacy or t<=4 else 481) for t in range(1,9)}
 summary=[]
 for t in range(1,9):
  f=p[t];v=g[f['rid']];req(integer(f,'rep')==0 and v['phase']=='x0_forward' and integer(v,'seq')==1 and integer(v,'status')==4 and integer(v,'pos')==8,'profile fence/phase')
  lo,hi,obs=(finite(v,k) for k in ('gpu_start','gpu_end','observed'));req(0<lo<hi<=obs,'GPU times invalid')
  host=finite(f,'host_total_ms');wait=finite(f,'host_commit_wait_ms');req(0<wait<=host+.25,'host timing')
  ks=per[t];count=sum(k[0] for k in ks.values());req(count==expected[t],f'T{t} counter calls {count} != expected {expected[t]} (possible silent skip)')
  if not legacy:
   for name,calls in [('nc_route2_dedup_xsv8',28),('nc_multi_gemv6_gguf_xsv8',68)]:
    req(ks.get(name,(0,0))[0]==calls,f'T{t} unexpected {name} count')
   req(sum(x[0] for n,x in ks.items() if n.startswith('nc_moe_fused_dedup_xsv8_'))==56,f'T{t} unexpected new expert count')
  families=collections.defaultdict(float)
  for n,(c,ms) in ks.items():families[family(n)]+=ms
  req(sum(families.values())>0 and all(families[k]>0 for k in ('multi_projection','single_projection_includes_head','expert_routed_and_shared','router','router_combine','gdp_state','dsa_state','norm_residual')),'missing/non-positive major stage family')
  summary.append(dict(T=t,profileGpuSpanMs=(hi-lo)*1000,hostTotalMs=host,hostWaitMs=wait,stageCounterSumMs=sum(ms for c,ms in ks.values()),counterCalls=count,families=dict(families),kernels=[dict(name=n,calls=c,stageCounterMs=ms) for n,(c,ms) in sorted(ks.items())]))
 verdict='LEGACY_REFERENCE_REPLAY_ONLY';numeric='LEGACY_T5_8_NUMERIC_DEVIATION_KNOWN';fpstatus='OLD_HARNESS_NO_FULL_ROW_SHA'
 if legacy:
  parity=lines(so,'X0_PARITY')
  req(len(parity)==8 and {int(x['t']) for x in parity}==set(range(1,9)) and all(integer(x,'argmax_diffs')==0 and integer(x,'nonfinite')==0 and integer(x,'repeat_equal')==1 for x in parity),'legacy parity receipt')
 else:
  req(integer(m,'actual_pos0')==8 and integer(m,'runtime_msl')==1,'runtime markers')
  v=one(lines(se,'R8_RUNTIME_MSL_LOADED'),'runtime load')
  req(v['source_sha256']==CAND_MSL and integer(v,'symbols')==184 and v['language']=='4.0' and integer(v,'fast_math')==0 and integer(v,'default_macros')==1 and v['offline_equivalence']=='NOT_VERIFIED','runtime identity')
  c=one(lines(se,'R8_X0_TARGET_FORWARD_COMPLETE'),'complete')
  req(integer(c,'timing_only_for_T5_8')==1 and integer(c,'same_slot_only')==1 and c['batch_invariance']=='NOT_VERIFIED','scope marker')
  prs,pse,*_=raw(prior,False,'timing','on')
  a,b,row,par=parse_fp(so,'stage-profile');aa,bb,rr,pp=parse_fp(prs,'timing')
  diffs=[]
  if a!=aa:diffs.append('sequential refs')
  for t in range(1,9):
   if b[t,0]!=bb[t,0] or par[t,0]!=pp[t,0]:diffs.append(f'T{t} aggregate')
   for i in range(t):
    if row[t,0,i]!=rr[t,0,i]:diffs.append(f'T{t} row{i}')
  fpstatus='EXACT_PRIOR_ON_UNINSTRUMENTED' if not diffs else 'PROFILE_PERTURBATION'
  verdict='DIAGNOSTIC_PROFILE_VALID_NUMERIC_BASELINE_FAIL' if not diffs else 'PROFILE_PERTURBATION_STOP_ATTRIBUTION'
  numeric='FAIL_EXISTING_R8_1_ON_T1_AND_T6_8_ENVELOPE; PROFILE IS NOT CORRECTNESS ACCEPTANCE'
  for item in summary:
   t=item['T'];item['bitDiffVsSequentialT1'],item['maxAbsVsSequentialT1']=par[t,0];item['priorUninstrumentedMatched']=not any(x.startswith(f'T{t} ') for x in diffs) and a==aa
  if diffs:raise ValueError(verdict+': '+', '.join(diffs))
 return dict(verdict=verdict,numericGate=numeric,fingerprintControl=fpstatus,scope='same-slot short prefix actual pos8..15; diagnostic counter timestamps not timing/serving or DRAM; profile one measured repeat, repeat_equal is trivial',rawSHA=dict(stdout=sha(so),stderr=sha(se)),os=os,selected=[x for x in summary if x['T'] in (1,4,8)],allWidths=summary)
def main():
 p=argparse.ArgumentParser();p.add_argument('--profile-dir',type=pathlib.Path,required=True);p.add_argument('--prior-on-dir',type=pathlib.Path);p.add_argument('--legacy-r8-0-replay',action='store_true');a=p.parse_args()
 try:
  req(a.legacy_r8_0_replay != bool(a.prior_on_dir),'choose legacy replay or prior ON control')
  print(json.dumps(profile(a.profile_dir,a.legacy_r8_0_replay,a.prior_on_dir),indent=2))
 except (ValueError,KeyError,TypeError,FileNotFoundError) as e:print(json.dumps(dict(verdict='E2_PROFILE_REJECTED',reason=str(e))));return 2
 return 0
if __name__=='__main__':sys.exit(main())
