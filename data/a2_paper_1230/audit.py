from stats import *
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(S))
from compact import score,get_x
fit=json.loads((S/'simple.json').read_text())['A2_075']
def audit(f):
    cfg=f.parent.name
    with np.load(f) as h:
        m=json.loads(str(h['meta']));t=h['tick'];rf=h['rf']
    assert key(m)==f.stem and m['frequency_ghz']==3
    assert bool(m['sr_stop'])==(m['stopped'] and m['geo_exact']<=1 and not m['collisions'])
    assert bool(m['false_stop'])==(m['stopped'] and m['geo_exact']>1)
    if cfg.startswith('val'):
        check(m,meta(D/'runs'/'val69'/f.name))
        assert m['method']=='V3_Omni'
    else:check(m,meta(S/'A2_075'/f.name))
    if cfg=='Abl_UncalStop':
        assert len(t)==0
        return dict(method=cfg,id=f.stem,scored=0,max_diff=0,threshold='rule')
    if cfg=='Abl_SingleChanA':assert np.array_equal(rf[:,4],rf[:,5])
    q=score(get_x(t[:,:14],rf),fit);e=np.max(abs(q-t[:,5]));assert e<1e-6,(e,f)
    tau=fit['tau'] if not cfg.startswith('val') else int(cfg[-2:])/100
    ok=(t[:,3]>=1.5)&(t[:,10]>=2)&(q>=tau)
    ii=np.flatnonzero(np.convolve(ok.astype(int),np.ones(4),mode='valid')==4)
    assert (not len(ii) and not m['stopped']) or (len(ii)==1 and ii[0]+3==len(t)-1 and m['stopped'])
    return dict(method=cfg,id=f.stem,scored=len(q),max_diff=e,threshold=tau)
if __name__=='__main__':
    files=sorted(D.glob('runs/*/*_[0-3].npz'))
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(audit,files,chunksize=4))
    assert len(rows)==1000;save('audit',rows)
    print(len(rows),sum(r['scored'] for r in rows),max(r['max_diff'] for r in rows))
