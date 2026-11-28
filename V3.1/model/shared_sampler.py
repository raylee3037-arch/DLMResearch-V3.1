"""Upstream-derived entropy-bound host sampler for discrete frame patches.
The per-step NumPy RNG and float64 accumulation follow the established project sampler; not bit-identical to the C++ RNG.
"""
import numpy as np

def _rng(seed,stage): return np.random.default_rng(np.random.SeedSequence([seed,stage]))

def sample(x,step_idx,max_steps,seed,prev_argmax):
    C,V=x.shape
    # Pinned llama.cpp host entropy-bound algorithm; independent per-step NumPy random stream.
    temp=0.4+0.4*((max_steps-step_idx)/max_steps)
    inv=np.float32(1.0/temp); rng=_rng(seed,step_idx+1)
    u=rng.random(C); renoise=rng.integers(V,size=C)
    h=np.empty(C); best=np.argmax(x,axis=1); picked=np.empty(C,dtype=np.int32)
    # Four rows at a time: don't allocate additional full C*V probability or CDF matrices.
    for i in range(0,C,4):
        a=x[i:i+4]*inv; a-=a.max(axis=1,keepdims=True)
        w=np.exp(a); norm=w.sum(axis=1,dtype=np.float64)
        h[i:i+len(a)]=np.log(norm)-(w*a).sum(axis=1,dtype=np.float64)/norm
        cdf=np.cumsum(w,axis=1,dtype=np.float64)
        for j,row in enumerate(cdf):
            picked[i+j]=min(V-1,np.searchsorted(row,u[i+j]*row[-1],side="left"))
    order=np.argsort(h,kind="stable")
    earlier=np.r_[0.,np.cumsum(h[order][:-1])]
    accept=order[earlier<=0.1]; renoise[accept]=picked[accept]
    best=tuple(map(int,best)); step=step_idx+1
    reason="stable_confident" if best==prev_argmax and h.mean()<0.005 else ("step_budget" if step==max_steps else "")
    return tuple(map(int,renoise)), best, step, float(inv), reason
