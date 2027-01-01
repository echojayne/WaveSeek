from pathlib import Path
import sys,inspect,textwrap,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'simple_range_1229'))
import run_simple as rs
from run_simple import wm,e,replace,np,ProcessPoolExecutor,mp
rs.mode='A2_075'
def patch(n,before,after):
 C=wm.WorldModelV3OmniBelief
 s=textwrap.dedent(inspect.getsource(getattr(C,n)))
 exec(compile(replace(s,before,after),'zdiag','exec'),vars(wm))
 setattr(C,n,getattr(wm,n))
patch('_run_area_corrected_local_256','w_loc, _, _ = marginalize_height_loglik(', 'w_loc, _, self.zloc_diag = marginalize_height_loglik(')
def record(b,mode,t):
 x,y,w=b.posterior_2d()
 combined=x is not b.px
 if combined:
  p=np.concatenate((b.p_z_given_xy[~b._local_covered_global_mask],b.zloc_diag))
 else:p=b.p_z_given_xy
 assert p.shape==(len(w),3) and abs(w.sum()-1)<1e-5
 px=p[np.argmin(np.hypot(x-mode[0],y-mode[1]))]
 return [t,*np.dot(w,p),*np.dot(b.weights(),b.p_z_given_xy),*px,int(combined),*mode]
e.zrecord=record
s=replace(rs.src,'    readings, ticks = [], []','    readings, ticks = [], []\n    zlog=[]')
s=replace(s,'                if cal_stop is not None and t >= survey_s:','''                if t>=survey_s:
                    zlog.append(zrecord(belief_v3,mode_xy,t))
                if cal_stop is not None and t >= survey_s:''')
s=replace(s,'rf=readings,tick=ticks,meta=json.dumps(out)','rf=readings,tick=ticks,meta=json.dumps(out),zlog=zlog,nodes=belief_v3.wm.z_nodes,prior=belief_v3.wm.z_prior')
exec(compile(s,'height_instrument','exec'),vars(e))
def run(task):
 e.TRACES=D/'traces';e.CACHE_DIR=D/'cache'
 for f in (e.TRACES,e.CACHE_DIR):f.mkdir(exist_ok=True)
 task['episodes']=[ep for ep in task['episodes'] if not (e.TRACES/(task['cluster_id']+'_'+str(ep['ep_idx'])+'.npz')).exists()]
 if task['episodes']:rs.run(task)
if __name__=='__main__':
 todo=rs.tasks('test')
 with ProcessPoolExecutor(max_workers=int(sys.argv[1]),mp_context=mp.get_context('spawn')) as pool:list(pool.map(run,todo))
