import numpy as np,csv
from scipy.stats import spearmanr
r=list(csv.DictReader(open('data/height.csv')))
def col(n):return np.array([float(q[n]) for q in r])
t,e,c=[col(n)*100 for n in ['true_m','est_m','fixed_m']]
sites=np.array([q['site'] for q in r])
sets=np.array([q['suite'] for q in r])
splits=['proc_std64','proc_hard48','icassp_30']
ok=col('replay_success')>0
allrows=np.ones(len(t),bool)
groups=[allrows]+[sets==s for s in splits]+[t<57,(t>=57)&(t<76),t>=76,ok,~ok]
def stats(y,ix):
 a=y[ix];b=t[ix];err=a-b
 return np.round([np.mean(abs(err)), np.mean(err**2)**.5,100*np.mean(abs(err)<=10+1e-8),np.mean(err),a.mean(),b.mean(),np.std(a),np.corrcoef(a,b)[0,1] if np.std(a)>1e-7 else 0],3)
def boot():
 rng=np.random.default_rng(1230); idx=[]
 for s in splits:
  m=np.array([np.flatnonzero(sites==j) for j in np.unique(sites[sets==s])])
  idx.append(m[rng.integers(len(m),size=(10000,len(m)))].reshape(10000,-1))
 return np.hstack(idx)
if __name__=='__main__':
 print('MAE RMSE hit bias est true std r')
 for i,g in enumerate(groups):
  print(i,sum(g),stats(e,g),stats(c,g)[:3])
 print('ranks',spearmanr(t,e),np.quantile(e,[0,.25,.5,.75,1]))
 for k in ['initial_m','at9s_or_last_m','at18s_or_last_m','global_m','mode_cond_m']:
  print(k,stats(col(k)*100,allrows))
 idx=boot()
 for d in [abs(e-t)-abs(c-t),((abs(e-t)<=10+1e-8)*1-(abs(c-t)<=10+1e-8))*100]:
  print(d.mean(),np.quantile(d[idx].mean(1),[.025,.975]))
 print('better',sum(abs(e-t)<abs(c-t)), 'sucs',sum(ok),'diff_final',np.quantile(abs(col('replay_dist_m')-col('archive_dist_m')),[.5,.9,1]))
 print('near 10',t[abs(abs(t-66.5)-10)<.06])

