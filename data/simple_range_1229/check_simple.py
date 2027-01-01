from radius import *
from compact import score,get_x
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
C=json.loads((D/'simple.json').read_text())
old=json.loads((D/'base_cal.json').read_text())
def one(f):
    with np.load(f) as h:
        m=json.loads(str(h['meta']));t=h['tick'];rf=h['rf']
    name=f.parent.name
    assert len(t) and len(rf) and t[-1,16]==int(m['stopped'])
    assert m['cluster_id']+'_'+str(m['ep_idx'])==f.stem
    r=end(f.stem,m,t);r.update(dist=m['geo_exact'],min_d=m['min_geo_dist_m'])
    f0=C[name] if name.startswith('A') else old
    q=score(get_x(t[:,:14],rf),f0)
    assert np.max(abs(q-t[:,5]))<1e-6
    ok=(t[:,3]>=1.5)&(t[:,10]>=2)&(q>=f0['tau'])
    ii=np.flatnonzero(np.convolve(ok.astype(int),np.ones(4),mode='valid')==4)
    assert (not len(ii) and not m['stopped']) or (len(ii)==1 and ii[0]+3==len(t)-1 and m['stopped'])
    assert (r['dist']<=1 and r['stop'] and not r['col'])==m['sr_stop']
    assert (r['dist']>1 and r['stop'])==m['false_stop']
    return (r,[m[k] for k in ['robot_start','tx_pose','p0_shift_db','suite']],len(t))
def ci(arms):
    out=[]
    for a,b in [('A2_100','orig'),('B','orig'),('A2_100','A0_100'),('A1_100','A0_100'),('A2_100','A1_100'),('A2_050','A2_100'),('A2_075','A2_100'),('A2_050','orig'),('A2_075','orig')]:
        if a not in arms or b not in arms:continue
        for g in [1,.75,.5]:
            rng=np.random.default_rng(1229)
            x=arms[a];y=arms[b]
            def vec(arr):
                return np.array([[r['stop'] and r['dist']<=g and not r['col'],r['stop'] and r['dist']>g] for r in arr],int)
            d=vec(x)-vec(y);ss={r['suite'] for r in x}
            samples=np.zeros((10000,2))
            for s in sorted(ss):
                ids=[r['id'].split('_')[0] for r in x if r['suite']==s]
                clusters=[d[[r['id'].split('_')[0]==c for r in x]].mean(0) for c in sorted(set(ids))]
                w=rng.multinomial(len(clusters),np.ones(len(clusters))/len(clusters),size=10000)
                samples+=(w@np.array(clusters))*np.array([100/(len(clusters)*3),400/len(x)])
            for j,label in enumerate(['macro_sr','pooled_fs']):
                lo,hi=np.percentile(samples[:,j],[2.5,97.5])
                out.append(dict(arm=a,reference=b,r=g,metric=label,more=int(sum(d[:,j]>0)),less=int(sum(d[:,j]<0)),low=round(lo,3),high=round(hi,3)))
    return out
def analyze():
    refs=read_csv(D/'ref_ep.csv');keys=sorted(r['id'] for r in refs if r['arm']=='original' and r['split']=='test')
    arms={};meta=None;logs=[];sg=[];summ=[];quality=[]
    for a in ['orig','A0_100','A1_100','A2_100','B','A2_075','A2_050']:
        fs=[D/a/(k+'.npz') for k in keys]
        if not all(f.is_file() for f in fs):print('incomplete',a,sum(f.is_file() for f in fs));continue
        with ProcessPoolExecutor(4) as pool: data=list(pool.map(one,fs,chunksize=4))
        rows,config,ticks=zip(*data)
        if meta is None:meta=config
        assert config==meta
        arms[a]=rows
        logs.extend(dict(arm=a,**r) for r in rows)
        summ.extend(stats(rows,'test',a))
        quality.append(dict(arm=a,episodes=len(rows),ticks=sum(ticks),verified='yes'))
        for s in sorted({r['suite'] for r in rows}):sg.extend(stats([r for r in rows if r['suite']==s],s,a))
    for k,v in [('online.csv',summ),('online_ep.csv',logs),('by_scenario.csv',sg),('ci.csv',ci(arms)),('verified.csv',quality)]:
        if v:write(k,v)
    print('measured',len(arms))
if __name__=='__main__':analyze()
