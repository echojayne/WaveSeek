from analysis_a2 import *
sys.path.insert(0,str(D.parent/'simple_range_1229'))
from compact import get_x
from collections import defaultdict
main={v['id'] for v in read('checks')};samples=[];peaks=[];rooms=defaultdict(lambda:defaultdict(list))
for f in sorted((D.parent/'simple_range_1229/A2_075').glob('*_[0-3].npz')):
    if f.stem not in main: continue
    z=np.load(f);t=z['tick'];r=z['rf'];m=json.loads(z['meta'].item());x=get_x(t,r)
    g=(t[:,3]>=1.5)&(t[:,10]>=2)
    d=t[:,14];ia=np.flatnonzero(g)
    if len(ia)==0:continue
    md=np.array([np.median(r[max(0,int(n)-24):int(n),4:6],axis=0) for n in t[:,4]])
    a=np.c_[md,x[:,-2:],t[:,6],t[:,5]]
    peak=ia[a[ia].argmax(axis=0)]
    peaks.append([f.stem,d[ia].min(),*d[peak],*(t[peak,0])])
    for j in ia:
        samples.append([f.stem,t[j,0],d[j],*a[j]])
        if d[j]<=2:rooms[m['suite']][f.stem.split('_')[0]].append([d[j]<=1,a[j,2],-a[j,3],*a[j,4:]])
save('features','id t d med_A med_B lift activity hit q',samples)
save('peaks','id min_d d_A d_B d_lift d_activity d_hit d_q t_A t_B t_lift t_activity t_hit t_q',peaks)
p=np.array([v[1:] for v in peaks]);b=p[p[:,0]<=1]
print('peaks',p.shape,b.shape,(b[:,1:7]<=1).sum(axis=0),np.sum((b[:,1]<=1)&(b[:,2]<=1)),np.sum((b[:,1]>1)&(b[:,2]>1)))
a=np.array([v[1:] for v in samples]);s=a[a[:,1]<=2]
for c in [s[s[:,1]<=1],s[s[:,1]>1]]:print(len(c),np.percentile(c[:,4:],[25,50,75],axis=0))
print([auc(s[:,1]<=1,s[:,j]*(-1 if j==5 else 1)) for j in range(4,8)])
print([len(v) for v in rooms.values()])
# Resample entire buildings within each suite, including those with no near-range ticks.
groups=[]
for suite in rooms:
    ids=sorted(set(v['id'].split('_')[0] for v in read('checks') if v['suite']==suite))
    groups.append([np.asarray(rooms[suite][i]).reshape(-1,5) for i in ids])
rng=np.random.default_rng(1229)
results=[]
for _ in range(2000):
    a=np.vstack([g[j] for g in groups for j in rng.integers(0,len(g),len(g))])
    results.append([auc(a[:,0],a[:,j]) for j in range(1,5)])
results=np.array(results)
print(np.percentile(np.c_[results,results[:,-1]-results[:,-2]],[2.5,97.5],axis=0))
save('peak_bootstrap','lift neg_activity hit q diff',np.c_[results,results[:,-1]-results[:,-2]])
