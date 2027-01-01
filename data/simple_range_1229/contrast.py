from radius import *
def compare(split,name):
    rows=read_csv(D/(name+'.csv'))
    out=[]
    for a,b in [('A2_075','A2_100'),('A2_075','orig'),('A2_050','A2_100'),('A2_050','orig'),('A2_100','orig'),('B','orig')]:
        X={r['id']:r for r in rows if r['arm']==a};Y={r['id']:r for r in rows if r['arm']==b}
        assert set(X)==set(Y)
        ids=sorted(X);n=len(ids)
        suites=np.array([X[k]['suite'] for k in ids]);rooms=np.array([k.split('_')[0] for k in ids])
        for g in [1,.75,.5]:
            def metric(x):
                return np.array([[int(r['stop']) and float(r['dist'])<=g and not int(r['col']),int(r['stop']) and float(r['dist'])>g] for r in [x[k] for k in ids]],float)
            z=metric(X)-metric(Y)
            rng=np.random.default_rng(1229);boot=np.zeros((10000,2));delta=np.zeros(2)
            for s in sorted(set(suites)):
                groups=sorted(set(rooms[suites==s]))
                cs=np.array([z[rooms==c].mean(0) for c in groups])
                w=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=10000)
                scale=np.array([100/(len(groups)*len(set(suites))),400/n])
                boot+=(w@cs)*scale;delta+=cs.sum(0)*scale
            for i,k in enumerate(['macro_sr','pooled_fs']):
                lo,hi=np.percentile(boot[:,i],[2.5,97.5])
                out.append(dict(split=split,arm=a,ref=b,r=g,metric=k,delta=round(delta[i],4),lo=round(lo,4),hi=round(hi,4),more=int(sum(z[:,i]>0)),less=int(sum(z[:,i]<0))))
    return out
if __name__=='__main__':write('paired.csv',compare('test','online_ep')+compare('extra96','extra96_ep'))
