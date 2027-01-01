from pathlib import Path
import csv,sys,json,numpy as np
D=Path(__file__).resolve().parent
H=D.parent/'dual_range_1229'
P=D.parent/'posterior_1229'
def read_csv(f):
    with open(f) as h:return list(csv.DictReader(h))
def write(f,rows):
    with open(D/f,'w') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def loadref(split):
    paths=H/'new' if split=='blind' else P/'probe'
    rows=read_csv(H/(split+'_episodes.csv'))
    ret={}
    for r in rows:
        if r['method']!='dual':continue
        key=r['episode']
        with np.load(paths/(key+'.npz')) as h:
            t=h['tick'];m=json.loads(str(h['meta']))
        ret[key]=(t,m,int(r['idx']) if int(r['trigger']) else None)
    return ret
def end(key,m,t,j=None):
    if j is None:
        stop=bool(m['stopped']);col=m['collisions'];d=t[-1,14] if stop and t[-1,16] else m['geo_final_dist_m']
        if stop:assert abs(d-m['geo_final_dist_m'])<.0006
        ratio=m['spl'] if m['sr_stop'] else 0
        soft=m['soft_spl'];time=m['sim_t_s'];minimum=m['min_geo_dist_m']
    else:
        stop=True;col=t[j,15];d=t[j,14];time=t[j,0];minimum=min(t[:j+1,14])
        L=max(m['start_geo_dist_m'],.5);ratio=L/max(L,t[j,3]);soft=(1-max(0,min(1,d/L)))*ratio if not col else 0
    return dict(id=key,suite=m['suite'],dist=d,stop=int(stop),col=int(col>0),t=time,min_d=minimum,spl=ratio,soft=soft)
def stats(rows,split,arm):
    out=[]
    for r in [1,.75,.5]:
        a=[]
        for v in rows:
            hit=v['dist']<=r and not v['col'];ok=v['stop'] and hit
            a.append([ok,hit,v['stop'] and v['dist']>r,ok*v['spl'],v['soft'],v['t'],v['col'],v['min_d']<=r])
        A=np.array(a,float);u=np.array([v['suite'] for v in rows]);mac=np.mean([A[u==s].mean(0) for s in set(u)],axis=0)
        n=A.sum(0).astype(int);d=[v['dist'] for v in rows if v['stop']]
        out.append(dict(split=split,arm=arm,r=r,n=len(a),success=n[0],reach=n[1],fs=n[2],coll=n[6],macro=round(mac[0]*100,3),macro_reach=round(mac[1]*100,3),spl=round(mac[3],5),soft=round(mac[4],5),mean_s=round(mac[5],2),stop_med=round(float(np.median(d)),4) if d else None,stop_p90=round(float(np.percentile(d,90)),4) if d else None))
    return out
if __name__=='__main__':
    out=[];logs=[]
    for split in ['test','blind','fresh']:
        ds=loadref(split)
        for arm in ['original','dual']:
            rows=[end(k,m,t,j if arm=='dual' else None) for k,(t,m,j) in ds.items()]
            out+=stats(rows,split,arm)
            logs.extend(dict(split=split,arm=arm,**r) for r in rows)
    write('ref.csv',out);write('ref_ep.csv',logs)
