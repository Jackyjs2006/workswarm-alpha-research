import numpy as np
import pandas as pd


def equal_weight_reference(target, common, minimum):
    """Descriptive return on the common cohort with enough finite outcomes."""
    usable = target.where(common & np.isfinite(target))
    return usable.mean(axis=1).where(usable.notna().sum(axis=1) >= minimum)


def ic_series(score, target, minimum=3):
    valid=score.notna() & target.notna()
    a,b=score.where(valid),target.where(valid)
    n=valid.sum(axis=1)
    varying=(a.max(axis=1)>a.min(axis=1))&(b.max(axis=1)>b.min(axis=1))
    pearson=a.corrwith(b,axis=1).where(varying)
    spearman=a.rank(axis=1).corrwith(b.rank(axis=1),axis=1).where(varying)
    return pd.DataFrame({'rank_ic':spearman.where(n>=minimum), 'pearson_ic':pearson.where(n>=minimum),'n':n})


def block_draws(x, block, reps, rng):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return np.array([])
    b=min(block,len(x)); k=int(np.ceil(len(x)/b))
    starts=rng.integers(0,len(x)-b+1,size=(reps,k))
    idx=(starts[:,:,None]+np.arange(b)).reshape(reps,-1)[:,:len(x)]
    return x[idx].mean(axis=1)


def uncertainty(x, block=20, reps=2000, seed=20261117):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if len(x)<2:return {'mean':None,'low':None,'high':None,'p':None,'n':len(x)}
    draws=block_draws(x,block,reps,np.random.default_rng(seed));mean=float(x.mean())
    lo,hi=np.quantile(draws,[.025,.975])
    # Null-centered block-bootstrap statistic, plus-one Monte Carlo correction.
    p=(1+np.sum(np.abs(draws-mean)>=abs(mean)))/(reps+1)
    return {'mean':mean,'low':float(lo),'high':float(hi),'p':float(p),'n':len(x)}


def contrast(early,late,block=20,reps=2000,seed=20261117):
    e=np.asarray(early,float);e=e[np.isfinite(e)]
    l=np.asarray(late,float);l=l[np.isfinite(l)]
    if min(len(e),len(l))<2:return {'difference':None,'low':None,'high':None,'p':None,'n_early':len(e),'n_late':len(l)}
    rng=np.random.default_rng(seed)
    draws=block_draws(l,block,reps,rng)-block_draws(e,block,reps,rng)
    diff=float(l.mean()-e.mean());lo,hi=np.quantile(draws,[.025,.975])
    return {'difference':diff,'low':float(lo),'high':float(hi),
            'p':float((1+np.sum(abs(draws-diff)>=abs(diff)))/(reps+1)), 'n_early':len(e),'n_late':len(l)}


def holm(p):
    finite=[(k,v) for k,v in p.items() if v is not None and np.isfinite(v)]
    ordered=sorted(finite,key=lambda x:x[1]);out={};current=0
    for i,(k,v) in enumerate(ordered):
        current=max(current,(len(ordered)-i)*v);out[k]=min(1.0,current)
    return out
