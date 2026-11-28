"""CPU model of qsa.metal raw-tail writes; not a GPU or full attention oracle."""
from itertools import product

def run(tail, start, keys):
    pooled = {}
    for cell, key in enumerate(keys, start):
        tail[cell % 4] = key
        if cell % 4 == 3:
            pooled[cell // 4] = sum(tail)
    return pooled

def trial(start, offered, keep, restore):
    base = [0]*4
    run(base, 0, list(range(1,start+1)))
    candidate = list(range(101,101+offered))
    replacement = list(range(201,209))
    ref = base.copy(); run(ref,start,candidate[:keep]); expected=run(ref,start+keep,replacement)
    actual=base.copy(); run(actual,start,candidate)
    if restore:
        actual=base.copy(); run(actual,start,candidate[:keep])
    got=run(actual,start+keep,replacement)
    return got == expected

if __name__ == '__main__':
    cases=[(s,n,k) for s,n in product(range(1,17),range(2,9)) for k in range(1,n)]
    bad=[c for c in cases if not trial(*c,False)]
    assert not trial(5,4,1,False)
    assert all(trial(*c,True) for c in cases)
    print(f'CPU tail model: {len(bad)}/{len(cases)} eager cases diverge; snapshot/replay {len(cases)}/{len(cases)} PASS')
