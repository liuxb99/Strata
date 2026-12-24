#!/usr/bin/env python3
"""Offline validation of receipts, not hardware benchmark."""
from pathlib import Path
import re,json
p=Path(__file__).parent
lines=(p/'stdout.log').read_text().splitlines()
cases=[]
for line in lines[:-1]:
    m=re.fullmatch(r'GRID_CASE T=(\d+) U=(\d+) rows=(\d+) R=(\d+) shared=(\d+) error=(\d+) arg_offset=(\d+) actual_x=(\d+) fence=Completed exact=1',line)
    assert m,line
    t,u,rows,r,sh,error,off,g=map(int,m.groups())
    ok=1<=t<=8 and 1<=u<=t*10 and error==0 and ((rows==4096 and r==4 and sh<=4096)or(rows==768 and r==2 and sh<=3072))
    expected=u*(rows//(4*r))+(sh+7)//8 if ok else 1
    assert off in (0,16) and expected==g,line
    cases.append({'valid':ok,'stage':rows,'arg_offset':off,'grid':g})
assert len(cases)==41
assert {c['arg_offset'] for c in cases}=={0,16}
assert len([x for x in cases if not x['valid']])==9
m=re.fullmatch(r'PASS native synthetic tracked same-CB indirect grid cases=(\d+) words_examined=(\d+) allocated_bytes=(\d+) no_model=1',lines[-1]);assert m
n,w,b=map(int,m.groups())
assert n==len(cases) and w==n*2*((80*4096+64)+(4096+64)) and b==2*((80*4096+64)+(4096+64))*4+64
assert (p/'status.txt').read_text().strip()=='rc=0 aborted=0' and not (p/'stderr.log').read_bytes()
samples=[]
for line in (p/'resources.log').read_text().splitlines():
    m=re.fullmatch(r'\S+ pressure=(\d+) free_pages=(\d+) swapout=(\d+)',line);assert m
    samples.append(tuple(map(int,m.groups())))
assert samples and all(s[0]==1 for s in samples) and len({s[2] for s in samples})==1
print(json.dumps({'scope':'offline receipt check only; actual logs from native fixture','cases':n,'valid_cases':sum(x['valid'] for x in cases),'invalid_cases':sum(not x['valid'] for x in cases),'exact_words':w,'explicit_buffer_bytes':b,'resource_samples':len(samples),'min_free_pages':min(s[1] for s in samples),'swapout_delta':0,'pass':True},indent=2))
