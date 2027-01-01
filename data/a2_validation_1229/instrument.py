"""Read-only diagnostics on a fresh A2 validation replay. No diagnostic state returned to controller."""
from __future__ import annotations
import sys,inspect,textwrap,json,time,math
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'simple_range_1229'))
import run_simple as rs
from run_simple import e,replace,wm,np,ProcessPoolExecutor,mp
import control.omni_safety_filter as sf
rs.mode="A2_075"
def patch(cls,mod,name,x,y):
    code=replace(textwrap.dedent(inspect.getsource(getattr(cls,name))),x,y)
    exec(compile(code,'instrumentation','exec'),vars(mod))
    setattr(cls,name,getattr(mod,name))
patch(sf.OmniSafetyFilter,sf,'filter_velocity','    self.v_prev = v_safe.copy()',"""    raw_ok,raw_clr=verify_braking_capsule(v_des,v_now,v_prev,pts,cfg)
    self.v_prev = v_safe.copy()
    audit_log.append([raw_ok,cap_ok,raw_clr,cap_clear,np.linalg.norm(v_des-v_safe),used_fallback,min_dist])""")
patch(wm.WorldModelV3OmniBelief,wm,'_compute_fast_location_eig_1batch','    return eigs',"""    if n_act>=2 and len(eig_log)<3 and audit_t>=4.5+len(eig_log)*9:
        eig_log.append(dict(t=audit_t,eigs=eigs.copy(),p=h_pz.copy(),b=h_bhat.copy(),v=h_bvar.copy(),w=h_w.copy(),xy=h_tx.copy(),mu=np.stack(mu_a_actions),sig=np.stack(sig_a_actions),act=np.array([[a[0],a[1],*a[2]] for a in actions])))
    return eigs""")
class Recorder:
    def __init__(self,spec):
        self.post=[];self.rad=[];self.seen=set();self.tr=[];self.path=[]
        wm.eig_log=[];sf.audit_log=[];wm.audit_t=0.
        self.spec=spec
    def capture(self,t,st,x,y,m,b,tx,mode,d,goal,want):
        a,c,p=b.posterior_2d()
        p=p.astype(float);p=p/max(1e-18,p.sum())
        dx,dy=tx[:2]
        r=np.hypot(a-dx,c-dy)
        dist=np.hypot(a-mode[0],c-mode[1])
        order=np.argsort(dist)
        r90=dist[order[min(len(order)-1,np.searchsorted(np.cumsum(p[order]),.9))]]
        err=math.hypot(mode[0]-dx,mode[1]-dy)
        self.tr.append([t,st.x,st.y,x,y,*mode,d,err,p[r<=1].sum(),p[r<=.5].sum(),r90,*goal,st.wheel_dist_m,len(b.keyframes),m.seen.mean(),len(sf.audit_log)])
        if want:
            h=np.histogram2d(a,c,bins=100,range=[[0,16],[0,16]],weights=p)[0]
            self.post.append(h.astype('float32'))
        if not b.keyframes:return
        k=b.keyframes[-1];mask=k.angle_mask>.5
        if k.kf_id in self.seen or mask.sum()<4 or k.mu_a is None:return
        self.seen.add(k.kf_id)
        z=int(np.argmin(abs(b.wm.z_nodes-tx[2])))
        ma,mb,sa,sb,_=b.wm.predict_keyframe(b.geo_feat_map,b.last_geo_map,b.segments,b.prop_graphs,(k.anchor_x,k.anchor_y),k.scan_angles_cw,k.angle_mask,np.array([tx[:2]],np.float32),rx_delta_xy=k.rx_delta_xy)
        for slot in np.flatnonzero(mask):
            self.rad.append([t,k.kf_id,slot,k.scan_angles_cw[slot],k.obs_a[slot],k.obs_b[slot],ma[0,z,slot],mb[0,z,slot],sa[0,z,slot],sb[0,z,slot],d])
    def store(self,name,rf,tick,out,tx):
        spec=self.spec
        pack=dict(rf=rf,tick=tick,meta=json.dumps(out),tx=tx,tr=self.tr,rad=self.rad,safe=sf.audit_log,post=self.post,path=self.path,segments=spec.collision_segments(),dims=[spec.width_x,spec.height_y],boxes=np.array([[o.cx,o.cy,o.sx,o.sy] for o in spec.obstacles if o.blocks_robot]))
        for j,a in enumerate(wm.eig_log):
            for k,v in a.items():pack[f'e{j}_{k}']=v
        np.savez_compressed(name.with_suffix(".tmp.npz"),**pack)
    def route(self,x,y,path):
        if not path:self.path.append([0,0,x,y]);return
        p=np.array([[x,y],*path])
        self.path.append([len(path),np.linalg.norm(np.diff(p,axis=0),axis=1).sum(),*path[-1]])
e.Recorder=Recorder;e.wm_diag=wm
src=replace(rs.src,'    readings, ticks = [], []','    readings, ticks = [], []\n    ins=Recorder(spec)')
src=replace(src,'                    belief_v3.update(occ_mapper','                    wm_diag.audit_t=t\n                    belief_v3.update(occ_mapper')
src=replace(src,'                if cal_stop is not None and t >= survey_s:','''                if t >= survey_s:
                    ins.capture(t,st,est_x,est_y,occ_mapper,belief_v3,tx_pose,mode_xy,d_geo_now,goal_xy,True)
                if cal_stop is not None and t >= survey_s:''')
src=replace(src,'        if t >= next_ctrl_t:','''                if t>=survey_s:ins.route(est_x,est_y,current_path)
        if t >= next_ctrl_t:''')
src=replace(src,'    np.savez_compressed(name.with_suffix(".tmp.npz"),rf=readings,tick=ticks,meta=json.dumps(out))','    ins.store(name,readings,ticks,out,tx_pose)')
exec(compile(src,'capture_a2','exec'),vars(e))
def run(task):
    e.TRACES=D/'traces';e.CACHE_DIR=D/'cache'
    for f in (e.TRACES,e.CACHE_DIR):f.mkdir(exist_ok=True)
    task['episodes']=[ep for ep in task['episodes'] if not (e.TRACES/(task['cluster_id']+'_'+str(ep['ep_idx'])+'.npz')).exists()]
    if task['episodes']:rs.run(task)
if __name__=='__main__':
    todo=rs.tasks('test')
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]),mp_context=mp.get_context('spawn')) as pool:list(pool.map(run,todo))
