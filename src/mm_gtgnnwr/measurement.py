"""Exact fitting-reference ranks and eight-domain numeric design operators."""
import numpy as np

def midrank(values,ref):
    s=np.sort(ref);return (np.searchsorted(s,values,'left')+np.searchsorted(s,values,'right'))/(2*len(s))

def rank(scores,years,n,by_year):
    out=np.full_like(scores,np.nan)
    for j in range(scores.shape[1]):
        for year in np.unique(years) if by_year else [None]:
            subset=np.ones(len(years),bool) if year is None else years==year
            ref=scores[:n,j][subset[:n]&np.isfinite(scores[:n,j])]
            if len(ref)<2 or np.ptp(ref)<1e-12:continue
            use=subset&np.isfinite(scores[:,j]);out[use,j]=midrank(scores[use,j],ref)
    return out

def average(x,axis=0):
    x=np.asarray(x);count=np.isfinite(x).sum(axis);return np.nansum(x,axis)/np.where(count,count,np.nan)

def design(controls,o,s,codes,covered,n):
    valid=np.isfinite(o)&np.isfinite(s);m=np.where(valid,(o+s)/2,np.nan);d=np.where(valid,s-o,np.nan)
    features=[];means=[];scales=[]
    for values in [m,d]:
        count=np.isfinite(values[:n]).sum(0)
        mu=np.divide(np.nansum(values[:n],axis=0),count,out=np.zeros(8),where=count>0)
        filled=np.where(np.isfinite(values),values-mu,0.)
        sd=filled[:n].std(0);z=filled/np.where(sd>1e-8,sd,1.);z[:,sd<=1e-8]=0.
        features.append(z);means.append(mu);scales.append(np.where(sd>1e-8,sd,1.))
    extra=np.c_[valid.astype(float),codes==1,codes==2,codes==3,codes==4,covered]
    mean=extra[:n].mean(0);sd=extra[:n].std(0)
    extra=(extra-mean)/np.where(sd>1e-8,sd,1.);extra[:,sd<=1e-8]=0.
    x=np.column_stack([controls,*features,extra]).astype('float32')
    assert np.isfinite(x).all()
    return x,dict(raw_o=o,raw_s=s,raw_m=m,raw_d=d,pair_valid=valid,rank_center=np.array(means),rank_scale=np.array(scales))
