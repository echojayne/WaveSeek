from compact import *
from radius import D,write
from scipy.optimize import minimize
import json
from concurrent.futures import ProcessPoolExecutor
def read(f):
    with np.load(f) as ep:
        t=ep['tick'];rf=ep['rf'];e=ep['errors'];m=json.loads(str(ep['meta']))
    x=get_x(t[:,:14],rf)
    assert np.allclose(score(x,old),t[:,5],atol=1e-7)
    return (m['suite'],x,t,e)
old=json.loads((D.parent/'ieee_cl_results_eqgain/val12_stopping_calibration.json').read_text())['V3_Omni']['cal_full']
def lr(x,y):
    mu=x.mean(0);sd=np.maximum(.001,x.std(0));a=np.c_[np.ones(len(x)),(x-mu)/sd]
    def loss(b):
        l=a@b;reg=b.copy();reg[0]=0
        return np.logaddexp(0,l).sum()-y@l+.5*(reg@reg), a.T@(expit(l)-y)+reg
    fit=minimize(loss,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B')
    assert fit.success
    b=fit.x[1:]/sd
    return dict(beta=[float(fit.x[0]-mu@b),*b.tolist()])
def pick(f,va,g):
    opts=[]; k=4
    probs=[score(x,f) for _,x,t,e in va]
    for tau in np.arange(.01,1,.01).round(2):
        win=fs=0;tm=[]
        for (_,x,t,e),p in zip(va,probs):
            keep=(p>=tau)&(t[:,3]>=1.5)&(t[:,10]>=2)
            jj=np.flatnonzero(np.convolve(keep.astype(int),np.ones(k),mode='valid')==k)
            if len(jj):
                j=jj[0]+k-1;win+=int(t[j,14]<=g and t[j,15]==0);fs+=int(t[j,14]>g);tm.append(t[j,0])
            else:tm.append(65.)
        opts.append(dict(tau=float(tau),success=win,fs=fs,mean_t=round(float(np.mean(tm)),4)))
    good=[r for r in opts if r['fs']<=2]
    if not good: raise ValueError(opts[-1])
    best=max(good,key=lambda r:(r['success'],-r['fs'],r['tau']))
    return {**f,**best,'radius':g},opts
def corr(sets):
    # Regress offset-invariant mean error on a continuous short-range basis in each channel.
    # Eliminate fixed channel offsets via per-episode weighted centering.
    sums=np.zeros((2,2))
    for _,x,t,e in sets:
        for c in [0,1]:
            v=1/(1+e[:,0]);u=e[:,1+c];w=e[:,3+c]**(-2)
            a=v-np.average(v,weights=w);b=u-np.average(u,weights=w)
            sums[c]+=[np.sum(w*a*b),np.sum(w*a*a)]
    return (sums[:,0]/sums[:,1]).tolist()
def residual_check(sets,c):
    rows=[]
    for k in [0,1]:
        for corrected in [False,True]:
            A=[]
            for _,x,t,e in sets:
                a=e[:,k+1]-int(corrected)*c[k]/(1+e[:,0])
                a=a-np.average(a,weights=e[:,k+3]**(-2))
                A.append(np.c_[np.sqrt(e[:,0]),a])
            z=np.vstack(A)
            for lo,hi in [(0,1),(1,2),(2,100)]:
                u=z[(z[:,0]>=lo)&(z[:,0]<hi),1]
                rows.append(dict(channel='AB'[k],corrected=corrected,dmin=lo,dmax=hi,n=len(u),bias=float(np.mean(u)),rmse=float(np.sqrt(np.mean(u*u)))))
    write('val_mu.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:ds=list(pool.map(read,sorted((D/'sample').glob('*.npz'))))
    tr=[r for r in ds if r[0]=='train'];va=[r for r in ds if r[0]=='val']
    assert len(tr)==96 and len(va)==48,(len(tr),len(va))
    X=np.vstack([r[1] for r in tr]);d=np.concatenate([r[2][:,14] for r in tr])
    lock={'mu':corr(tr)};print(lock,flush=True);residual_check(va,lock['mu'])
    logs=[]
    for g in [1.,.75,.5]:
        for n in [0,1,2]:
            key='A%d_%03d'%(n,round(g*100))
            f=lr(X[:,:5+n],(d<=g).astype(float));lock[key],opts=pick(f,va,g)
            logs.extend(dict(model=key,**r) for r in opts)
            print(key,lock[key],flush=True)
    write('thresholds.csv',logs)
    (D/'simple.json').write_text(json.dumps(lock,indent=2))
