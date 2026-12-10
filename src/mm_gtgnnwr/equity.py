"""Community summaries matching the saved-scenario analysis definitions."""
import numpy as np

def health_equity(b1, b4, c1, c4, n1, n4):
    """Return combined mean burden change and change in absolute group gap."""
    if min(n1,n4)<10:
        return dict(qualified=False,health_change=np.nan,absolute_gap_change=np.nan)
    return dict(qualified=True,health_change=(n1*c1+n4*c4)/(n1+n4),
                absolute_gap_change=abs(b4+c4-b1-c1)-abs(b4-b1))

def supported_gap(gap, shared_level):
    """Clip a requested D to the joint O/S [0,1] support with M fixed."""
    m=np.asarray(shared_level,dtype=float)
    limit=2*np.minimum(m,1-m)
    if np.any((m<0)|(m>1)):
        raise ValueError('Shared levels must lie in [0,1]')
    return np.clip(gap,-limit,limit)
