import argparse,re,json,sys
p=argparse.ArgumentParser();p.add_argument("baseline");p.add_argument("candidate");p.add_argument("--steps",required=True,type=int);a=p.parse_args()
rx=re.compile(r'^SLOT_TOKENS slot=(\d+) prompt=(\d+) name=([^:\s]+):((?: \d+)+)$')
def read(path):
    rows={}; terminal=0
    for l in open(path):
        l=l.rstrip('\n\r')
        if l.startswith('SLOT_PROBE slots=4 '):terminal+=1
        if l.startswith('SLOT_TOKENS '):
            m=rx.fullmatch(l)
            if not m:raise ValueError('malformed token row')
            slot,prompt=map(int,m.group(1,2));name=m.group(3);tokens=tuple(map(int,m.group(4).split()))
            if slot in rows or len(tokens)!=a.steps or any(not 0<=x<262144 for x in tokens):raise ValueError('invalid/duplicate token row')
            rows[slot]=(prompt,name,tokens)
    if terminal!=1 or set(rows)!=set(range(4)):raise ValueError('missing terminal/slots')
    return rows
A,B=read(a.baseline),read(a.candidate)
expected=[8,12,16,20]
if any(A[i][:2]!=(expected[i],f'slot{i}') or B[i][:2]!=A[i][:2] for i in range(4)):raise ValueError('unexpected/mismatched prompt descriptors')
m={str(i):sum(x!=y for x,y in zip(A[i][2],B[i][2])) for i in range(4)}
print(json.dumps(dict(status='PASS_EXACT_ALL_TOKENS' if not any(m.values()) else 'FAIL',token_count=4*a.steps,mismatch_counts=m,initial_prefill_token_compared=True)))
sys.exit(int(any(m.values())))
