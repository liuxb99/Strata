# Static numeric model of KV quantization error (no model weights, no inference).
import numpy as np
rng=np.random.default_rng(0)
def q4_0(x):
    x=x.reshape(-1,32); amax_i=np.argmax(np.abs(x),1); m=x[np.arange(len(x)),amax_i]
    d=(m/-8).astype(np.float16).astype(np.float32); idd=np.where(d!=0,1/d,0)
    q=np.clip(np.floor(x*idd[:,None]+8.5),0,15)-8; return (q*d[:,None]).reshape(-1)
def q8_0(x):
    x=x.reshape(-1,32); a=np.abs(x).max(1); d=(a/127).astype(np.float16).astype(np.float32)
    idd=np.where(a>0,127/a,0); q=np.clip(np.rint(x*idd[:,None]),-127,127); return (q*d[:,None]).reshape(-1)
def e4m3(v):
    s=np.sign(v); a=np.abs(v); e=np.floor(np.log2(np.maximum(a,2**-9))); e=np.clip(e,-6,8)
    step=2.0**(e-3); r=np.round(a/step)*step; return s*np.minimum(r,448)
def fp8g(x):
    x=x.reshape(-1,128); a=np.abs(x).max(1); sc=2.0**np.ceil(np.log2(np.maximum(a,1e-30)/448))
    return (e4m3(x/sc[:,None])*sc[:,None]).reshape(-1)
for name,gen in [("gauss",lambda n:rng.standard_normal(n)),("student-t3",lambda n:rng.standard_t(3,n))]:
    x=gen(256*4000).astype(np.float32); x16=x.astype(np.float16).astype(np.float32)
    for qn,f in [("Q4_0",q4_0),("Q8_0",q8_0),("FP8E4M3/g128",fp8g)]:
        y=f(x16.copy()); rel=np.linalg.norm(y-x16)/np.linalg.norm(x16)
        # attention logit error: s = q.k/16, D=256
        K=x16.reshape(-1,256); Kq=y.reshape(-1,256); Q=rng.standard_normal((64,256)).astype(np.float32)
        ds=(Q@(Kq-K).T)/16; s=(Q@K.T)/16
        print(f"{name:10s} {qn:13s} relRMS={rel*100:6.3f}%  logit_err_rms={ds.std():.4f} (logit std {s.std():.3f}, ratio {ds.std()/s.std()*100:.2f}%)")
