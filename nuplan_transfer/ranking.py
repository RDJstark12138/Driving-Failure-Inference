import numpy as np
METRICS=('score','collision','offroad','completion','ttc_strict','comfort_strict')
OBJECTIVES=('score','offroad','completion','ttc_strict','comfort_strict')
def choose(prediction,seen,objective,budget=500,batch_size=25):
    if objective not in OBJECTIVES:raise ValueError(objective)
    p=np.asarray(prediction,dtype=float)
    assert p.ndim==2 and p.shape[1]==6
    assert len(seen)==len(set(seen)) and len(seen)<=budget
    candidates=np.setdiff1d(np.arange(len(p)),np.asarray(seen,dtype=int))
    values=p[candidates,METRICS.index(objective)]
    assert np.isfinite(values).all() and ((0<=values)&(values<=1)).all()
    risk=values if objective=='offroad' else 1-values
    n=min(batch_size,budget-len(seen),len(candidates))
    return candidates[np.argsort(-risk,kind='stable')[:n]].tolist()
def failures(values,objective):
    x=np.asarray(values,dtype=float);valid=np.isfinite(x)
    hit=(x<.5) if objective=='score' else ((x==1) if objective=='offroad' else (x==0))
    return int((hit&valid).sum()),int(valid.sum()),int((~valid).sum())
