"""Compare separately captured stdout of real A/B diagnostic runs; never infer missing data."""
import argparse,re,json,sys,math
p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');p.add_argument('--steps',type=int,required=True);a=p.parse_args()
pat=re.compile(r'^COHORT_RECEIPT step=(\d+) slot=(\d+) pos=(\d+) lease=(\d+) token=(\d+) logits_sha256=([0-9a-f]{64}) active_kv_sha256=([0-9a-f]{64}) gdp_sha256=([0-9a-f]{64}) last_route_scratch_sha256=([0-9a-f]{64})$')
def read(path):
    s=open(path).read().splitlines(); rows={}
    for l in s:
        if l.startswith('COHORT_RECEIPT'):
            m=pat.fullmatch(l)
            if not m: raise ValueError('corrupt receipt '+l)
            g,slot,pos,lease,tok=map(int,m.groups()[:5]); k=(g,slot)
            if k in rows or not lease or tok>=262144:raise ValueError('duplicate/invalid receipt')
            rows[k]=[pos,lease,tok,*m.groups()[5:]]
    if set(rows)!={(g,i) for g in range(1,a.steps) for i in range(4)}:raise ValueError('missing receipt')
    if sum(l.startswith('SLOT_PROBE slots=4 ') for l in s)!=1:raise ValueError('missing successful terminal probe')
    return rows,s
A,sa=read(a.baseline);B,sb=read(a.candidate)
if any(l.startswith('COHORT_MODE ') for l in sa) or 'COHORT_MODE head_only=1 stateful_batch=0 model_loads=1 receipts=1' not in sb:raise ValueError('wrong A/B roles')
fields=['position','lease','token','logits','active_kv','gdp','last_route_scratch']
d={f:sum(A[k][i]!=B[k][i] for k in A) for i,f in enumerate(fields)}
head=[]
for l in sb:
    if l.startswith('COHORT_HEAD '):
        v=dict(x.split('=',1) for x in l.split()[1:]);g=int(v['step'])
        if g in [y['step'] for y in head] or int(v['rows'])!=4:raise ValueError('invalid head sample')
        h={k:float(x) for k,x in v.items() if k not in ('step','rows')}
        if any(not math.isfinite(x) or x<=0 for x in h.values()):raise ValueError('invalid Metal timing')
        head.append({'step':g,**h})
if {y['step'] for y in head}!=set(range(1,a.steps)):raise ValueError('missing head timing')
out=dict(status='PASS_EXACT_RECEIPT_PARITY' if not any(d.values()) else 'FAIL',rows=len(A),mismatch_counts=d,
         head_measurements=head,scope='full logits SHA256, active KV, entire initialized GDP, last route scratch only; no per-layer route trace; diagnostic timings not production throughput')
print(json.dumps(out,indent=2));sys.exit(1 if any(d.values()) else 0)
