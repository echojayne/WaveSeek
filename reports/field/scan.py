from pathlib import Path
import json,collections,statistics as st,math
def q(a,f=.5):
 a=sorted(a); k=(len(a)-1)*f;i=int(k);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(k-i)
D={};err={}
for p in sorted((Path(__file__).resolve().parents[2]/'data/real_robot_logs_20261223/logs').glob('*.jsonl')):
 k=p.stem[8:]
 d=D[k]=[]
 for i,l in enumerate(p.open()):
  try:d.append(json.loads(l))
  except:err[k]=i+1
def g(k):
 if not D[k]:return '空文件'
 if D[k][-1]['wheel_m']<=0:return '无累计轮程'
 return '密集室内' if k>='20261223_184332' else '走廊及联调'
if __name__=='__main__':
 print(len(D),err,collections.Counter(g(k) for k in D))
 for k,d in D.items():
  if not d:continue
  a=d[-1]
  if g(k)=='无累计轮程': print(k,'zero',a['t'])
  elif k in err or a['state']=='STOP' or k>='20261223_184332':print(k,a['t'],a['wheel_m'],a['state'],a['q_t'],q([u['plan_ms'] for u in d]),round(q([u['plan_ms'] for u in d],.95),2))
 for label in ['走廊及联调','密集室内','全部']:
  sets=[d for k,d in D.items() if d and d[-1]['wheel_m']>0 and (label=='全部' or g(k)==label)]
  print(label,len(sets),sum(map(len,sets)),collections.Counter(d[-1]['state'] for d in sets),*[st.median([d[-1][a] for d in sets]) for a in ['t','wheel_m']],*[st.median(q([u['plan_ms'] for u in d],a) for d in sets) for a in [.5,.95]])
