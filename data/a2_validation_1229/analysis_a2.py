import numpy as np,csv,json,sys
from pathlib import Path
from scipy.stats import pearsonr,rankdata
D=Path(__file__).resolve().parent
def save(f,header,rows):
    with (D/(f+'.csv')).open('w') as h:
        w=csv.writer(h);w.writerow(header.split());w.writerows(rows)
def read(k):return list(csv.DictReader(open(D/(k+'.csv'))))
def auc(y,s):
    y=np.asarray(y,bool);n=sum(y)
    return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def run():
    files=sorted((D/'traces').glob('*_[0123].npz'))
    assert len(files)==192
    power=[];tracks=[];checks=[];plans=[];stops=[];events=[];legal=[];snap=[];val=[]
    for f in files:
        key=f.stem;z=np.load(f);m=json.loads(z['meta'].item());x=z['tr'];tt=z['tick'];tx=z['tx']
        ori=np.load(D.parent/'simple_range_1229/A2_075'/f.name);mo=json.loads(ori['meta'].item());t=ori['tick']
        for k in ['robot_start','tx_pose','p0_shift_db','suite','ep_idx','cluster_id']:assert m[k]==mo[k],k
        assert np.allclose(tt[:,0],x[:,0]) and np.max(abs(tt[:,14]-x[:,7]))<1e-5
        assert np.allclose(x[:,8],np.linalg.norm(x[:,5:7]-tx[:2],axis=1))
        assert len(x)==len(z['post'])
        checks.append([key,m['suite'],int(m['sr_stop']),int(mo['sr_stop']),int(m['stopped']),int(m['collisions']>0),m['geo_exact'],mo['geo_exact'],m['sim_t_s'],mo['sim_t_s'],x[0,8],x[-1,8],x[0,9],x[-1,9],m['start_geo_dist_m'],m['wheel_dist_m'],m['spl'],m['difficulty']])
        for a,b in zip(x,tt):tracks.append([key,*a,b[5]])
        for second in (2.25,9,18,27,36,45,54,63):
            ii=np.argmin(abs(x[:,0]-second))
            if abs(x[ii,0]-second)<.1:snap.append([key,second,x[ii,8],x[ii,9],x[ii,11],x[ii,7]])
        u=z['rad'];h=[[],[]]
        for kid in np.unique(u[:,1]) if len(u) else []:
            r=u[u[:,1]==kid];o=r[:,4:6];pred=r[:,6:8];sig=r[:,8:10]
            for c in range(2):
                v=o[:,c];a=pred[:,c];err=v-a;ref=np.median(h[c]) if h[c] else np.nan
                for i in range(len(v)):
                    power.append([key,r[i,0],int(kid),'AB'[c],int(r[i,2]),r[i,3],v[i],a[i],sig[i,c],v[i]-v.mean(),a[i]-a.mean(),err[i]-ref,r[i,10]])
                h[c].extend(err)
        v=z['safe'];legal.append([key,len(v),*[( (v[:,0]==i)&(v[:,1]==j)).sum() for i,j in [(0,0),(0,1),(1,0),(1,1)]],sum(v[:,5]),sum(v[:,4]>.01),int(m['collisions']>0)])
        path=z['path']
        assert len(path) in [len(x),len(x)-1]
        for i,a in enumerate(path[:len(x)-1]):
            dx=np.linalg.norm(a[2:4]-x[i,3:5]);dy=np.linalg.norm(a[2:4]-x[i+1,3:5])
            plans.append([key,x[i,0],a[0],a[1],dx,dx-dy,np.linalg.norm(x[i,12:14]-a[2:4]),x[i,7]-x[i+1,7]])
        can=(t[:,3]>=1.5)&(t[:,10]>=2);high=t[:,5]>=.69;ok=can&high
        p=np.convolve(ok.astype(int),np.ones(4),'valid')
        assert bool(mo['stopped'])==(4 in p)
        if mo['stopped']:assert np.argmax(p==4)+3==len(t)-1
        for i,r in enumerate(t):stops.append([key,r[0],r[14],r[5],r[6],int(can[i]),int(high[i]),int(r[16])])
        ix=np.flatnonzero(ok);reach=np.flatnonzero(t[:,14]<=1)
        events.append([key,len(ix)>0,t[ix[0],14] if len(ix) else -1,mo['stopped'],mo['geo_exact'],(t[-1,0]-t[reach[0],0]) if len(reach) and mo['sr_stop'] else -1])
    save('tracks','id t x y slam_x slam_y mode_x mode_y d_goal mode_error mass1 mass05 r90 goal_x goal_y wheel n_kf seen safe_count score',tracks)
    save('checks','id suite win orig stop col d orig_d t orig_t err0 errend mass0 massend start length spl difficulty',checks)
    save('snap','id t err p r90 d',snap);save('power','id t k channel slot deg obs mu sigma centered_y centered_mu causal_error d',power)
    save('safety','id frames fail_fail fail_pass pass_fail pass_pass fallback change01 collision',legal);save('planning','id t nodes length euclidean progress projected_shift geod_progress',plans)
    save('stops','id t d q hit eligible high stop',stops);save('events','id trigger d_first stop d_end delay',events)
    print('rerun',np.sum(np.array(checks)[:,2:6].astype(int),0),'mismatch',sum(r[2]!=r[3] for r in checks))
    for k in ['A','B','AB']:
        a=np.array([r[6:] for r in power if r[3] in k],float)
        b=a[np.isfinite(a[:,5])]
        print(k,len(a),np.corrcoef(a[:,3],a[:,4])[0,1],np.mean(abs(a[:,3]-a[:,4])),len(b),np.median(abs(b[:,5])),np.mean(abs(b[:,5])<=b[:,2]),np.mean(abs(b[:,5])<=2*b[:,2]))
        print('sigma',[(len(v),round(np.mean(v[:,2]),2),round(np.mean(abs(v[:,5])),2)) for v in np.array_split(b[b[:,2].argsort()],5)])
    s=np.array([r[1:] for r in snap]);c=np.array([r[10:14] for r in checks],float)
    print('endpoints',np.median(c,0),np.mean(c,0))
    for t in np.unique(s[:,0]):
        a=s[s[:,0]==t];print(t,len(a),np.median(a[:,1]),np.mean(a[:,2]),np.mean(a[:,1]<=a[:,3]))
    print('safety',np.sum([v[1:] for v in legal],axis=0))
    p=np.array([r[1:] for r in plans]);a=p[p[:,3]>=1];print('plan',len(p),len(a),np.mean(a[:,4]>0),np.median(a[:,4]),np.mean(a[:,2]>a[:,3]*1.2),np.mean(a[:,5]>.3))
    s=np.array([r[1:] for r in stops]);b=s[(s[:,1]<=2)&(s[:,4]==1)]
    print('stop',len(s),len(b),auc(b[:,1]<=1,b[:,2]),auc(b[:,1]<=1,b[:,3]))
    for i,j in [(0,.5),(.5,.75),(.75,1),(1,2),(2,4),(4,999)]:
        d=s[(s[:,1]>i)&(s[:,1]<=j)&(s[:,4]==1)];print(i,j,len(d),np.median(d[:,2]),np.mean(d[:,5]))
    print('first',sum(r[1] for r in events),sum(r[2]>1 for r in events),'delay',np.median([r[-1] for r in events if r[-1]>=0]))
if __name__=='__main__':run()
