import re,sys,json,statistics,bisect
from pathlib import Path
def analyze(log, lanes=4):
    runs=[[] for _ in range(lanes)]
    for b,n,t in re.findall(r'DF2_LANE_TOKEN (\d+) (\d+) (\d+)',log):
        b,n,t=map(int,(b,n,t))
        if b>=lanes: continue
        if n==0:runs[b].append([])
        if not runs[b]:raise ValueError("missing lane start")
        r=runs[b][-1]
        if n!=len(r):raise ValueError("non-contiguous token index")
        r.append(t)
    if len(set(map(len,runs)))!=1:raise ValueError("unequal run counts")
    result=[]
    for group in zip(*runs):
        if min(map(len,group))<3:continue
        lo=max(r[1] for r in group);hi=min(r[-1] for r in group)
        if hi<=lo:continue
        def rates(a,b):
            return [(bisect.bisect_right(r,b)-bisect.bisect_right(r,a))*1e6/(b-a) for r in group]
        v=rates(lo,hi)
        windows=[rates(a,a+5000000) for a in range(lo,hi-4999999,1000000)]
        result.append(dict(tokens=list(map(len,group)),common_s=(hi-lo)/1e6,lane_tps=v,sum_tps=sum(v),windows_5s=windows))
    return result
if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1]).read_text().rsplit('engine started:',1)[-1]),indent=2))
