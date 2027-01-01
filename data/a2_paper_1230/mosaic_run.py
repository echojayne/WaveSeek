from run import *
bids=[1,3,4,7,9,11,13,15,17,20,22,25]
def worker(t):
    e.TRACES=P/'mosaic';e.CACHE_DIR=P/'mosa_cache';r.M[r.mode]['tau']=.69
    for f in [e.TRACES,e.CACHE_DIR]:f.mkdir(exist_ok=True)
    f=e.TRACES/(t['cluster_id']+'_2.npz')
    if f.exists():return
    r.run(t)
    a=r.np.load(f);b=r.np.load(S/'A2_075'/f.name)
    print(f.stem, r.np.array_equal(a['rf'],b['rf']),json.loads(str(a['meta']))['geo_exact']-json.loads(str(b['meta']))['geo_exact'],flush=True)
if __name__=='__main__':
    tasks=[t for t in e.build_suite_tasks('icassp_30',['V3_Omni'],save_all_icassp_traj=True) if int(t['b_id']) in bids]
    tasks.sort(key=lambda t:int(t['b_id'])!=9)
    for t in tasks:t['episodes']=t['episodes'][:3]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('spawn')) as pool:list(pool.map(worker,tasks))

