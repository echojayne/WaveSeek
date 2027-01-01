from collect import *
import numpy as np
def residual(b,tx):
    k=b.keyframes[-1]
    mask=k.angle_mask>.5
    if not mask.any() or k.mu_a is None:return []
    wm=b.wm; z=int(np.argmin(abs(wm.z_nodes-tx[2])))
    ma,mb,sa,sb,_=wm.predict_keyframe(b.geo_feat_map,b.last_geo_map,b.segments,b.prop_graphs,(k.anchor_x,k.anchor_y),k.scan_angles_cw,k.angle_mask,np.array([tx[:2]],dtype=np.float32),rx_delta_xy=k.rx_delta_xy)
    d2=np.sum((np.array(tx[:2])-[k.anchor_x,k.anchor_y]-k.rx_delta_xy)**2,axis=1)
    return np.c_[d2,k.obs_a-ma[0,z],k.obs_b-mb[0,z],sa[0,z],sb[0,z]][mask].tolist()
e.residual=residual
e.TRACES=OUT/'sample'
for p in (e.CACHE_DIR,e.TRACES):p.mkdir(exist_ok=True)
src=replace(s,'    readings, ticks = [], []','    readings, ticks, errors = [], [], []')
src=replace(src,'                    cal_speed_cap = c_dir["speed_cap_mps"]','''                    if c_dir["state"]=="STOP":
                        cal_stop.state=c_dir["state"]="HOLD"
                        c_dir["speed_cap_mps"]=.12
                        c_dir["complementary_scan"]=True
                    errors.extend(residual(belief_v3,tx_pose))
                    cal_speed_cap = c_dir["speed_cap_mps"]''')
src=replace(src,'rf=readings,tick=ticks,meta=','rf=readings,tick=ticks,errors=errors,meta=')
exec(compile(src,'sample_training_only','exec'),vars(e))
if __name__=='__main__':
    todo=[]
    for label,ind in [('train',list(range(56,68))+list(range(100,112))),('val',list(range(34,40))+list(range(142,148)))]:
        e.STD_16_IDS=ind
        for task in e.build_suite_tasks('proc_std64',['V3_Omni']):
            task['suite']=label
            if not all((e.TRACES/(task["cluster_id"]+"_"+str(x["ep_idx"])+".npz")).exists() for x in task['episodes']):todo.append(task)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]),mp_context=mp.get_context('spawn')) as pool:list(pool.map(run,todo))
