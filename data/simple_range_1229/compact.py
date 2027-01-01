"""One score using the original five posterior descriptors and at most two RF features."""
import numpy as np
from scipy.special import expit
def rf_pair(r,x,y):
    a=r[-24:,4:6]
    if len(a)<2:return [0.,0.]
    activity=np.median(abs(np.diff(a,axis=0)),axis=0).mean()
    hist=r[:-24]
    ref=hist[np.hypot(hist[:,1]-x,hist[:,2]-y)>=1.5]
    if len(ref)<24:ref=hist
    lift=min(np.median(a,axis=0)-np.median(ref[:,4:6],axis=0)) if len(ref) else 0.
    return [float(lift),float(activity)]
def get_x(t,rf):
    out=[]
    for i,j in enumerate(t):
        p=np.clip(j[6],.0001,.9999)
        z=t[max(i-3,0):i+1,11:13]
        drift=np.linalg.norm(z-z[-1],axis=1).max() if i else 2.
        out.append([np.log(p/(1-p)),-min(j[9],4.),np.log1p(j[10]),-min(drift,3.),-min(j[8],4.),*rf_pair(rf[:int(j[4])],j[1],j[2])])
    return np.array(out)
def score(X,fit):
    return expit(fit['beta'][0]+X[:,:len(fit['beta'])-1]@fit['beta'][1:])
