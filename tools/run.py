"""Frozen simulation; always use a new output directory."""
from pathlib import Path
import os,sys,time,tempfile,argparse,json
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT/'data/simple_range_1229'),str(ROOT)]
import run_simple as rs
cfg=json.loads((ROOT/'releases/WaveSeek-A2_075-20261229/snapshot/frozen.json').read_text())
def run_one(pair):
    dest,task=pair
    rs.OUT=Path(dest)
    rs.work((cfg['arm'],task))
if __name__=='__main__':
    p=argparse.ArgumentParser(description='WaveSeek offline simulation')
    p.add_argument('--count',type=int,default=1,help='1 to 192 tasks, in archived order')
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    if not 1<=a.count<=192 or not 1<=a.jobs<=48:p.error('count 1..192, jobs 1..48')
    assert rs.M[cfg['arm']]==cfg['stop']
    assert rs.e.ROOT.resolve()==ROOT
    (ROOT/'runs').mkdir(exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix=time.strftime('%Y%m%d-%H%M%S-'),dir=ROOT/'runs'))
    todo=[];left=a.count
    for t in rs.tasks('test'):
        if not left:break
        t['episodes']=t['episodes'][:left]
        todo.append((dest,t));left-=len(t['episodes'])
    assert left==0
    print(dest,flush=True)
    with rs.ProcessPoolExecutor(max_workers=min(a.jobs,len(todo)),mp_context=rs.mp.get_context('spawn')) as pool:
        list(pool.map(run_one,todo))
    records=[json.loads(str(rs.np.load(f)['meta'])) for f in sorted((dest/cfg['arm']).glob('*.npz'))]
    assert len(records)==a.count
    (dest/'results.json').write_text(json.dumps(records,indent=2))
    print('WaveSeek:',len(records),'episodes,',sum(bool(r['sr_stop']) for r in records),'successful. Output:',dest)
