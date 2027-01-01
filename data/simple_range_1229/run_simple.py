from collect import *
import numpy as np,textwrap
from compact import rf_pair
import control.world_model_planner_v3_omni as wm
import control.terminal_bayes_controller as stop
from functools import wraps
# One ONNX worker per process to avoid contention in the batched simulation.
initcode=textwrap.dedent(inspect.getsource(wm.ONNXSpatialEMWorldModelV3Omni.__init__))
exec(compile(replace(initcode,'opts.intra_op_num_threads = 4','opts.intra_op_num_threads = 1'),'ort_single','exec'),vars(wm))
wm.ONNXSpatialEMWorldModelV3Omni.__init__=wm.__init__
M=json.loads((OUT/'simple.json').read_text()) if (OUT/'simple.json').exists() else {}
mode='orig'
_orig_predict=wm.ONNXSpatialEMWorldModelV3Omni.predict_keyframe
@wraps(_orig_predict)
def corrected(self,geo_feat_map,geo_map,segments,prop_graphs,rx_xy,scan_angles_cw,angle_mask,tx_xy,rx_delta_xy=None,geod_precomp=None,timing_accum=None):
    a,b,sa,sb,ml=_orig_predict(self,geo_feat_map,geo_map,segments,prop_graphs,rx_xy,scan_angles_cw,angle_mask,tx_xy,rx_delta_xy,geod_precomp,timing_accum)
    if mode=='B':
        xy=np.asarray(rx_xy,np.float32)[None,:]+(rx_delta_xy if rx_delta_xy is not None else np.zeros((6,2),np.float32))
        w=1/(1+(tx_xy[:,0,None]-xy[None,:,0])**2+(tx_xy[:,1,None]-xy[None,:,1])**2)
        a+=M['mu'][0]*w[:,None,:]
        b+=M['mu'][1]*w[:,None,:]
    return a,b,sa,sb,ml
wm.ONNXSpatialEMWorldModelV3Omni.predict_keyframe=corrected
def set_ctrl(ctrl,r,x,y):
    if mode.startswith('A'):
        fit=M[mode]
        ctrl.beta=np.array(fit['beta']);ctrl.tau=fit['tau']
        ctrl.power=rf_pair(np.array(r),x,y)[:len(ctrl.beta)-6]
    else:ctrl.power=[]
ctrl=textwrap.dedent(inspect.getsource(stop.CalibratedBayesStopController.update_plan_tick))
ctrl=replace(ctrl,'z = float(np.clip(np.dot(self.beta, feats[: len(self.beta)]), -30.0, 30.0))','''if self.power:feats=np.r_[feats,self.power]
    z = float(np.clip(np.dot(self.beta, feats[: len(self.beta)]), -30.0, 30.0))''')
exec(compile(ctrl,'score_only','exec'),vars(stop))
stop.CalibratedBayesStopController.update_plan_tick=stop.update_plan_tick
e.set_ctrl=set_ctrl
src=replace(s,'                    c_dir = cal_stop.update_plan_tick(','                    set_ctrl(cal_stop,readings,est_x,est_y)\n                    c_dir = cal_stop.update_plan_tick(')
src=replace(src,'    name = TRACES /','    out["geo_exact"]=float(geo_final)\n    name = TRACES /')
exec(compile(src,'simple_online','exec'),vars(e))
def work(pair):
    global mode
    mode,task=pair
    e.TRACES=OUT/mode
    e.CACHE_DIR=OUT/'simulation_cache'/mode
    e.CACHE_DIR.mkdir(exist_ok=True,parents=True)
    e.TRACES.mkdir(exist_ok=True)
    if all((e.TRACES/(task['cluster_id']+'_'+str(x['ep_idx'])+'.npz')).exists() for x in task['episodes']):return
    run(task)
def tasks(split):
    if split=='test':
        return sum([e.build_suite_tasks(k,['V3_Omni']) for k in ['proc_std64','proc_hard48','icassp_30']],[])
    if split=='val':
        e.STD_16_IDS=[*range(34,40),*range(142,148)]
        todo=e.build_suite_tasks('proc_std64',['V3_Omni'])
    else:
        e.STD_16_IDS=list(range(86,98));e.HARD_12_IDS=list(range(166,178))
        todo=e.build_suite_tasks('proc_std64',['V3_Omni'])+e.build_suite_tasks('proc_hard48',['V3_Omni'])
    for t in todo:t['suite']=split+('_std' if t['room_id']<100 else '_hard')
    return todo
if __name__=='__main__':
    args=sys.argv[3:];todo=tasks(sys.argv[2]);pairs=[(m,t) for t in todo for m in args]
    print(len(pairs),'tasks',args,flush=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]),mp_context=mp.get_context('spawn')) as pool:list(pool.map(work,pairs))
