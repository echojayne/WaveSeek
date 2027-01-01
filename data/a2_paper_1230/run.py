from pathlib import Path
import sys,os,json,time
P=Path(__file__).resolve().parent
S=P.parent/'simple_range_1229'
sys.path.insert(0,str(S))
import run_simple as r
from run_simple import e,mp,ProcessPoolExecutor
r.mode='A2_075'
assert r.M[r.mode]['tau']==.69
src=r.replace(r.src,'c_b_db=float(nf["c_b_db"])','c_b_db=float(nf["c_a_db"] if method=="Abl_SingleChanA" else nf["c_b_db"])')
exec(compile(src,'a2_experiment','exec'),vars(e))
arms=['Abl_NoTopoReach','Abl_FixedHeight','Abl_GaussianLik','Abl_FixedSigma','Abl_NoEIG','Abl_SingleChanA','Abl_UncalStop']
taus=[.30,.45,.55,.62,.69,.76,.83,.90]
def run(item):
    tag,task=item
    e.TRACES=P/'runs'/tag
    e.CACHE_DIR=P/'cache'/tag
    for folder in (e.TRACES,e.CACHE_DIR):folder.mkdir(exist_ok=True,parents=True)
    task['methods']=[tag if tag.startswith('Abl') else 'V3_Omni']
    r.M[r.mode]['tau']=int(tag[-2:])/100 if tag.startswith('val') else .69
    task['episodes']=[ep for ep in task['episodes'] if not (e.TRACES/(task['cluster_id']+'_'+str(ep['ep_idx'])+'.npz')).exists()]
    if task['episodes']:r.run(task)
if __name__=='__main__':
    a=e.build_suite_tasks('ablations_30',arms)
    v=r.tasks('val')
    items=[(m,t) for t in a for m in arms]+[('val%02d'%round(tau*100),t) for t in v for tau in taus]
    import random
    random.Random(1230).shuffle(items)
    print(len(items),sum(len(t['episodes']) for _,t in items),flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]),mp_context=mp.get_context('spawn')) as pool:list(pool.map(run,items))

