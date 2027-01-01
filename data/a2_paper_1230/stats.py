from pathlib import Path
import numpy as np,csv,json,sys,collections,math
D=Path(__file__).resolve().parent
E=D.parent/'ieee_cl_results_eqgain';S=D.parent/'simple_range_1229'
suites=['proc_std64','proc_hard48','icassp_30']
names=['B3-Omni','TrackerBots','Ly-RSS','PIRL-WIN','RadioUNet-C','IPP-Net','TransPathNet','WaveSeek A2']
codes=['B3_Omni','TrackerBots','Ly_RSS','PIRL_WIN','RadioUNet_C','IPP_Net','TransPathNet','V3_Omni']
alias=dict(zip(codes,names));A=names[-1]
arms=['Abl_NoTopoReach','Abl_FixedHeight','Abl_GaussianLik','Abl_FixedSigma','Abl_NoEIG','Abl_SingleChanA','Abl_UncalStop']
def save(k,ls):
    with (D/(k+'.csv')).open('w') as w:
        t=csv.DictWriter(w,fieldnames=list(ls[0]));t.writeheader();t.writerows(ls)
def read(k):return list(csv.DictReader((D/(k+'.csv')).open()))
def key(m):return m['cluster_id']+'_'+str(m['ep_idx'])
def meta(f):
    with np.load(f) as z:return json.loads(str(z['meta']))
def check(a,b):
    for k in ('robot_start','tx_pose','p0_shift_db','frequency_ghz','difficulty','cluster_id','ep_idx'):assert a[k]==b[k],(k,key(a),a[k],b[k])
def pack(m,label,suite=None):
    d=m.get('geo_exact',m['geo_final_dist_m']);v=int(m['sr_stop'])
    assert abs(m['rf_auc']-v*max(781-m['rf_acqs'],0)/780)<.00006
    return dict(method=label,suite=suite or m['suite'],id=key(m),cluster=m['cluster_id'],difficulty=m['difficulty'],sr=v,reach=int(m['sr_reach']),spl=m['spl'],soft=m['soft_spl'],auc=m['rf_auc'],rf=m['rf_acqs'],path=m['wheel_dist_m'],time=m['sim_t_s'],d=d,fs=int(m['false_stop']),collision=int(m['collisions']>0),stopped=int(m['stopped']),sr05=int(v and d<=.5))
def collect():
    d={k:{} for k in names+['old']}
    for s in suites:
        for line in (E/(s+'.jsonl')).read_text().splitlines():
            m=json.loads(line);k=key(m);n=alias[m['method']]
            if n==A:
                d['old'][k]=meta(S/'orig'/(k+'.npz'));check(m,d['old'][k])
                a=meta(S/'A2_075'/(k+'.npz'));check(m,a);m=a
            d[n][k]=m
    for n in d:
        assert len(d[n])==192
        for k in d[n]:check(d[A][k],d[n][k])
    return d
def avg(a,k):return np.mean([r[k] for r in a])
def summary(a,tag,split,macro=False):
    b=[[r for r in a if r['suite']==s] for s in suites] if macro else [a]
    row=dict(method=tag,split=split,n=len(a))
    for k in ['sr','reach','spl','soft','auc','time','sr05']:row[k]=np.mean([avg(g,k) for g in b])
    row.update(wins=sum(v['sr'] for v in a),fs=sum(v['fs'] for v in a),timeouts=sum(not v['stopped'] for v in a),collisions=sum(v['collision'] for v in a))
    return row
def paired(data,order,splits):
    result=[];cols=['sr','reach','spl','auc'];rng=np.random.default_rng(1230)
    for lab,groups,macro in splits:
        arrays=[];sizes=[]
        for sub in groups:
            ids=sorted(set(v['cluster'] for v in data if v['suite']==sub))
            base=np.zeros((len(ids),len(order),len(cols)))
            ns=np.zeros(len(ids))
            for v in data:
                if v['suite']==sub and v['method'] in order:
                    i=ids.index(v['cluster']);j=order.index(v['method']);ns[i]+=int(j==0);base[i,j]+=[v[c] for c in cols]
            assert np.ptp(ns)==0
            sizes.append(len(ids)*ns[0]);arrays.append(base/ns[:,None,None])
        wt=np.ones(len(groups))/len(groups) if macro else np.array(sizes)/sum(sizes)
        effect=sum(w*a.mean(0) for w,a in zip(wt,arrays))
        bs=sum(w*a[rng.integers(len(a),size=(10000,len(a)))].mean(1) for w,a in zip(wt,arrays))
        diff=bs[:,0:1]-bs
        delta=effect[0:1]-effect
        # Two-sided paired whole-cluster label exchange. Hold suite weights fixed.
        raw=np.concatenate([w*(a[:,0:1,0]-a[:,:,0])/len(a) for w,a in zip(wt,arrays)])
        null=(2*rng.integers(2,size=(99999,len(raw)),dtype=np.int8)-1)@raw
        p=(1+(abs(null)>=np.abs(delta[:,0])-1e-10).sum(0))/100000
        ix=np.argsort(p[1:])+1;adjusted=p.copy();adjusted[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(ix),0,-1)))
        for i,n in enumerate(order):
            row=dict(split=lab,method=n,sr=effect[i,0])
            for j,c in enumerate(cols):
                lo,hi=np.quantile(diff[:,i,j],[.025,.975]);row[c+'_delta']=delta[i,j];row[c+'_lo']=lo;row[c+'_hi']=hi
            row.update(p=p[i],holm=adjusted[i]);result.append(row)
    return result
def main():
    d=collect();raw=[];metrics=[];curves=[]
    for n in d:
        rows=[pack(m,n) for m in d[n].values()];raw+=rows
        for tag,part in [('macro',rows)]+[(s,[v for v in rows if v['suite']==s]) for s in suites]+[('hard_external',[v for v in rows if v['suite']!=suites[0]]),('all192',rows)]:
            metrics.append(summary(part,n,tag,tag=='macro'))
            if tag not in ['macro',suites[1],suites[2]]:continue
            weights=np.array([1/(3*{suites[0]:64,suites[1]:48,suites[2]:80}[v['suite']]) if tag=='macro' else 1/len(part) for v in part])
            for kind,grid in [('rf',np.arange(1,781)),('path',np.unique([0,5,10,15,20,25,30]+[v['path'] for v in part if v['sr']]))]:
                success=np.array([v[kind] if v['sr'] else 1e6 for v in part])
                a=(grid[:,None]>=success[None,:])@weights
                if kind=='rf':assert abs(a.mean()-metrics[-1]['auc'])<.00006
                for t,y in zip(grid,a):curves.append(dict(method=n,split=tag,kind=kind,x=t,sr=y))
    save('episodes',raw);save('metrics',metrics);save('curves',curves)
    save('paired',paired(raw,[A]+names[:-1],[('macro',suites,True)]+[(s,[s],False) for s in suites]))
    for r in metrics:
        if r['split']=='macro':print(r['method'],*[round(r[k],4) for k in ['sr','reach','spl','soft','auc','fs','collisions']])
def finish():
    d=collect();raw=[];ab=[];vr=[];vrows=[]
    targets=[k for k,m in d[A].items() if m['suite']==suites[1] or (m['suite']==suites[2] and m['difficulty']=='nlos')]
    assert len(targets)==88
    for arm in [A]+arms:
        a=[]
        for k in targets:
            m=d[A][k];z=m if arm==A else meta(D/'runs'/arm/(k+'.npz'));check(m,z)
            if arm!=A:assert z['method']==arm
            r=pack(z,arm,m['suite']);a.append(r);raw.append(r)
        ab.append(summary(a,arm,'88'))
        for s in suites[1:]:ab.append(summary([r for r in a if r['suite']==s],arm,s))
    save('ablation',ab);save('ablation_raw',raw);save('ablation_ci',paired(raw,[A]+arms,[('88',suites[1:],False)]))
    for s in sorted((D/'runs').glob('val*')):
        a=[pack(meta(f),s.name) for f in sorted(s.glob('*_[0123].npz'))]
        assert len(a)==48
        if vr:assert [v['id'] for v in a]==[v['id'] for v in vr[:48]]
        vr+=a
        t=summary(a,s.name,'48');t['tau']=int(s.name[-2:])/100;t['sr075']=np.mean([v['sr'] and v['d']<=.75 for v in a]);t['fs075']=sum(v['stopped'] and v['d']>.75 for v in a)
        vrows.append(t)
    assert len(vr)==384
    save('threshold',vrows);save('threshold_raw',vr)
def timing():
    r=[];ts=[];base=D.parent.parent/'deployment';bb=base/'baselines';p=bb/'pirl_win_eqgain';p=p/json.loads((p/'manifest.json').read_text())['selected_ckpt']
    inputs=[[],[],[],[p],[bb/'radiounet_c.onnx'],[bb/'ipp_net.onnx'],[bb/'transpathnet.onnx'],list((base/'v3_omni_scaled').glob('*.onnx'))]
    for f in sorted((D/'timing').glob('*.json')):
        a=json.loads(f.read_text());assert len(a)==8
        for m in a:
            check(m,a[0]);z=m['timing'];r.append(dict(id=key(m),method=alias[m['method']],n=len(z),p50=np.median(z),p95=np.percentile(z,95),over=sum(t>450 for t in z),wall_ms=' '.join('%.4f'%t for t in z)))
    assert len(r)==96
    for n,fs in zip(names,inputs):
        t=[a for a in r if a['method']==n];assert len(t)==12
        ts.append(dict(method=n,p50=np.median([a['p50'] for a in t]),p95=np.median([a['p95'] for a in t]),p95_min=min(a['p95'] for a in t),p95_max=max(a['p95'] for a in t),over=sum(a['over'] for a in t),total=sum(a['n'] for a in t),MiB=sum(f.stat().st_size for f in fs)/2**20,files=' '.join(f.name for f in fs)))
    save('latency',ts);save('latency_raw',r)
if __name__=='__main__':
    for mode in sys.argv[1:]:globals()[mode]()

