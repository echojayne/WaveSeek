from check_simple import *
if __name__=='__main__':
    keys=sorted(r['id'] for r in read_csv(D/'ref_ep.csv') if r['arm']=='original' and r['split']=='blind')
    assert len(keys)==96
    summary=[];logs=[];meta=None
    for a in ['orig','B','A2_100','A2_075','A2_050']:
        with ProcessPoolExecutor(4) as pool: data=list(pool.map(one,[D/a/(k+'.npz') for k in keys],chunksize=4))
        rows,config,ticks=zip(*data)
        if meta is None:meta=config
        assert config==meta
        logs.extend(dict(arm=a,**r) for r in rows)
        summary.extend(dict(verified_ticks=sum(ticks),**r) for r in stats(rows,'extra96',a))
    write('extra96.csv',summary);write('extra96_ep.csv',logs)
