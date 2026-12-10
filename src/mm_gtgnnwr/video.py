"""Outcome-blind video8 scoring and fitting-reference normalization."""
import numpy as np

DOMAINS = ('Natural space','Urban form','Walkability','Safety','Vitality','Heat','Air quality','Traffic')

def semantic_projection(normalized_embeddings, adverse_minus_favourable):
    """Inputs use the same pinned SigLIP2 revision. No health target is used."""
    import torch
    assert torch.cuda.is_available(), 'CUDA required; no CPU inference fallback'
    vectors=torch.as_tensor(normalized_embeddings,device='cuda',dtype=torch.float32)
    contrasts=torch.as_tensor(adverse_minus_favourable,device='cuda',dtype=torch.float32)
    assert vectors.shape[1]==contrasts.shape[1] and contrasts.shape[0]==8
    with torch.inference_mode(): scores=(vectors@contrasts.T).cpu().numpy()
    assert np.isfinite(scores).all()
    return scores

def normalize_video8(raw, available, quality, fitting_count, enabled):
    """Exact executed18-column construction after source/date/location exclusion."""
    raw=np.array(raw,copy=True);available=np.asarray(available,bool)
    raw[~available]=np.nan;n=int(fitting_count)
    valid=np.isfinite(raw);count=valid[:n].sum(0)
    mu=np.divide(np.nansum(raw[:n],axis=0),count,out=np.zeros(8),where=count>0)
    centred=np.where(valid,raw-mu,0);sd=centred[:n].std(0)
    active=(count>=2)&(sd>1e-8)&bool(enabled)
    z=centred/np.where(sd>1e-8,sd,1);z[:,~active]=0;flags=valid&active[None,:]
    video=np.c_[z,flags.astype(float),quality,available.astype(float)].astype('float32')
    assert video.shape==(len(raw),18) and np.isfinite(video).all()
    return video, dict(mean=mu,scale=sd,active=active)
