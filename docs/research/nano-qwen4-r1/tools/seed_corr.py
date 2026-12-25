# Static illustration: same RNG stream (Strata default seed 42) vs independent streams.
# Two different "prompts" = two different next-token distributions with similar shape (Zipf-like, permuted ids).
import numpy as np
rng=np.random.default_rng(1)
def pick_rank(p,u):  # inverse-CDF over sorted probs, as sample_token does
    return int(np.searchsorted(np.cumsum(p),u*p.sum()))
same=indep=0; N=20000
for _ in range(N):
    a=rng.uniform(0.8,1.4); b=a*rng.uniform(0.9,1.1)
    r=np.arange(1,2049); pa=r**-a; pb=r**-b
    u=rng.random(); u2=rng.random()
    ra=pick_rank(pa,u); rb=pick_rank(pb,u); rb2=pick_rank(pb,u2)
    same+=ra==rb; indep+=ra==rb2
print(f"P(same rank chosen) with shared u-stream: {same/N:.3f}; with independent seeds: {indep/N:.3f}")
