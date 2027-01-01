from pathlib import Path
import numpy as np,csv,sys,zlib
from scipy.special import logsumexp
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
N=2048
def one(f):
    out=[]
    z=np.load(f)
    for j in range(3):
        get=lambda k:z[f'e{j}_{k}']
        if f'e{j}_eigs' not in z:continue
        fast=get('eigs')
        if len(fast)<2:continue
        p=get('p').astype(float);p/=p.sum(1,keepdims=True)
        w=get('w');w=w/w.sum()
        var=get('v').clip(0)
        mean=get('mu').astype(float)+get('b')[None,:,:,None]
        std=get('sig').astype(float)
        rng=np.random.default_rng(zlib.crc32((f.stem+str(j)).encode()))
        idx=rng.choice(len(w)*3,N,p=(p*w[:,None]).ravel())
        i=idx//3;k=idx%3
        eps=rng.normal(size=(N,6));delta=rng.normal(size=N)*np.sqrt(var[i,k])
        res=[]
        for u,s in zip(mean,std):
            y=u[i,k]+eps*s[i,k]+delta[:,None]
            # shared unknown offset gives diagonal + rank-one covariance per (site,height).
            ii=1/s**2
            b=1+var*ii.sum(-1)
            det=np.log(b)+2*np.log(s).sum(-1)
            val=[]
            for h in range(0,N,256):
                d=y[h:h+256,None,None,:]-u
                q=(d*d*ii).sum(-1)-var/b*((d*ii).sum(-1)**2)
                l=logsumexp(-.5*(q+det)+np.log(np.maximum(p,1e-300)),axis=2)
                val.append(l[np.arange(len(l)),i[h:h+256]]-logsumexp(l+np.log(np.maximum(w,1e-300)),axis=1))
            res.append(np.concatenate(val))
        r=np.array(res);mc=r.mean(1);a=int(fast.argmax());b=int(mc.argmax())
        if np.ptp(mc)<1e-9 or np.ptp(fast)<1e-9:continue
        rank=float(spearmanr(fast,mc).statistic)
        out.append(dict(id=f.stem,t=float(get('t')),n=len(fast),top=int(a==b),rho=rank,mc_best=mc[b],mc_chosen=mc[a],mc_avg=mc.mean(),regret=mc[b]-mc[a],mc_err=np.mean(r.std(1)/np.sqrt(N)),fast=' '.join(map(str,fast)),mc=' '.join(map(str,mc))))
    return out
if __name__=='__main__':
    files=sorted((D/'traces').glob('*_[0123].npz'));assert len(files)==192
    with ProcessPoolExecutor(10) as pool:rows=sum(pool.map(one,files),[])
    with open(D/'eig.csv','w') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(len(rows),len(set(r['id'] for r in rows)),sum(r['n'] for r in rows))
    for k in ['top','rho','mc_best','mc_chosen','mc_avg','regret','mc_err']:print(k,np.mean([x[k] for x in rows]),np.median([x[k] for x in rows]))

