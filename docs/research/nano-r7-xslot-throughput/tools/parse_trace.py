import re,sys,statistics as st
f=sys.argv[1]
cbs=[];heads=[];coh=[]
for line in open(f):
    m=re.match(r'RID_GPU rid=(\d+) phase=(\S+) seq=(\d+) pos=(\d+) gpu_start=([\d.]+) gpu_end=([\d.]+) observed=([\d.]+)',line)
    if m:
        cbs.append(dict(rid=int(m[1]),ph=m[2],seq=int(m[3]),s=float(m[5]),e=float(m[6]),o=float(m[7])));continue
    m=re.match(r'Q8_SERVICE_COHORT requests=(\d+) rows=(\d+) head_dispatches=(\d+) original_dispatches=(\d+) head_gpu_ms=([\d.]+) gather_gpu_ms=([\d.]+) scatter_gpu_ms=([\d.]+)',line)
    if m: coh.append(tuple(float(x) for x in m.groups()))
print("CBs",len(cbs),"cohort events",len(coh))
dec=[c for c in cbs if c['ph']=='decode_dmtp' and c['e']-c['s']>0.002]
d=[ (c['e']-c['s'])*1e3 for c in dec]
print("decode_dmtp big CB n=%d med=%.2f p10=%.2f p90=%.2f ms"%(len(d),st.median(d),sorted(d)[len(d)//10],sorted(d)[9*len(d)//10]))
# concurrency at CB midpoint
def conc(c):
    mid=(c['s']+c['e'])/2
    return sum(1 for o in dec if o['s']<=mid<=o['e'])
byc={}
for c in dec: byc.setdefault(conc(c),[]).append((c['e']-c['s'])*1e3)
for k in sorted(byc): print(" concurrency %d: n=%d median %.2f ms"%(k,len(byc[k]),st.median(byc[k])))
# union of GPU busy over decode window
iv=sorted((c['s'],c['e']) for c in cbs if c['ph']!='prefill')
t0=min(c['s'] for c in dec);t1=max(c['e'] for c in dec)
u=0;cs,ce=None,None
for s,e in iv:
    if s<t0 or e>t1: continue
    if cs is None: cs,ce=s,e
    elif s<=ce: ce=max(ce,e)
    else: u+=ce-cs; cs,ce=s,e
if cs is not None: u+=ce-cs
summ=sum((c['e']-c['s']) for c in cbs if c['ph']!='prefill' and c['s']>=t0 and c['e']<=t1)
print("window %.1f ms, union busy %.1f ms (%.0f%%), sum CB %.1f ms, overlap factor %.2f"%((t1-t0)*1e3,u*1e3,100*u/(t1-t0),summ*1e3,summ/u))
if coh:
    import collections
    by=collections.defaultdict(list)
    for r in coh: by[(int(r[0]),int(r[1]),int(r[2]))].append(r[4])
    for k,v in sorted(by.items()): print(" cohort req=%d rows=%d disp=%d n=%d head_ms med=%.3f"%(k+(len(v),st.median(v))))
    g=[r[5] for r in coh if r[5]>0];s=[r[6] for r in coh if r[6]>0]
    if g: print(" gather med %.3f ms scatter med %.3f ms"%(st.median(g),st.median(s)))
    print(" total head_gpu %.1f ms over %d events"%(sum(r[4] for r in coh),len(coh)))
# per rid gaps between consecutive decode CBs (CPU+wait time not on that rid's GPU)
import collections
rr=collections.defaultdict(list)
for c in sorted(cbs,key=lambda c:c['s']):
    if c['ph'].startswith('decode'): rr[c['rid']].append(c)
gaps=[]
for rid,l in rr.items():
    for a,b in zip(l,l[1:]): gaps.append((b['s']-a['e'])*1e3)
if gaps: print("per-rid gap between consecutive CBs med %.2f p90 %.2f ms n=%d"%(st.median(gaps),sorted(gaps)[9*len(gaps)//10],len(gaps)))
