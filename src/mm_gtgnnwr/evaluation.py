"""Study metric definitions; score only after freezing all predictions."""
import numpy as np
import pandas as pd

def metrics(observed,predicted):
    y=np.asarray(observed,dtype=float);p=np.asarray(predicted,dtype=float)
    assert y.shape==p.shape and y.ndim==1 and np.isfinite(y).all() and np.isfinite(p).all()
    e=p-y;den=np.square(y-y.mean()).sum()
    return dict(n=len(y),rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))),
                bias=float(e.mean()),r2=float(1-np.square(e).sum()/den)if den>0 else np.nan)

def direction_scores(frame):
    """frame columns: model,case,observed,predicted; repeated directions retained."""
    return pd.DataFrame([dict(model=m,case=c,**metrics(z.observed,z.predicted))
                         for(m,c),z in frame.groupby(['model','case'],sort=False)])

def paired_rmse(scores,primary='MM'):
    q=scores.pivot(index='case',columns='model',values='rmse');rows=[]
    for name in q:
        if name==primary:continue
        v=q[name]-q[primary]
        rows.append(dict(comparison=name,mean_gain=v.mean(),median_gain=v.median(),
                         q25=v.quantile(.25),q75=v.quantile(.75),
                         primary_lower=int((v>0).sum()),equal=int((v==0).sum()),primary_higher=int((v<0).sum())))
    return pd.DataFrame(rows)
