import inspect
import scripts.eval_ieee_cl_benchmark as ev
original=inspect.getsource(ev.run_single_episode)
from run import *
import onnxruntime as ort
old=ort.InferenceSession.__init__
def init(self,path_or_bytes,sess_options=None,*args,**kw):
    opts=sess_options or ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    return old(self,path_or_bytes,opts,*args,**kw)
ort.InferenceSession.__init__=init
s=r.replace(original,'    assert_omni_engine(eng)','    readings=[]\n    assert_omni_engine(eng)')
s=r.replace(s,'            if belief_b3 is not None:\n                belief_b3.add_observation(rec)','            if method=="V3_Omni":readings.append([t,est_x,est_y,obs_world_cw,rec.c_a_db,rec.c_b_db,st.wheel_dist_m])\n            if belief_b3 is not None:\n                belief_b3.add_observation(rec)')
s=r.replace(s,'                    c_dir = cal_stop.update_plan_tick(','                    if method=="V3_Omni":set_ctrl(cal_stop,readings,est_x,est_y)\n                    else:cal_stop.power=[]\n                    c_dir = cal_stop.update_plan_tick(')
s=r.replace(s,'    return out','    out["timing"]=plan_latencies_ms\n    return out')
exec(compile(s,'walltime','exec'),vars(e))
def bench(item):
    import drjit as dr
    dr.set_thread_count(1)
    i,task=item
    e.CACHE_DIR=P/'timing_cache'/str(i);e.CACHE_DIR.mkdir(exist_ok=True,parents=True)
    task.update(rf_b_offset_db=0.,calib_path=str(e.ROOT/'data/ieee_cl_results_eqgain/val12_stopping_calibration.json'),pirl_dir=str(e.ROOT/'deployment/baselines/pirl_win_eqgain'))
    task['methods']=task['methods'][i%8:]+task['methods'][:i%8]
    file=P/'timing'/('%02d.json'%i)
    if file.exists():return
    _,rows=e._worker_run_room_task(task)
    file.write_text(json.dumps(rows));print(i,task['cluster_id'],[a['plan_p95_ms'] for a in rows],flush=True)
if __name__=='__main__':
    (P/'timing').mkdir(exist_ok=True)
    items=[]
    for suite in ['proc_std64','proc_hard48','icassp_30']:
        tasks=e.build_suite_tasks(suite,e.MAIN_7_METHODS+['PIRL_WIN'])
        for j in range(4):
            t=tasks[j];t['episodes']=[t['episodes'][j]]
            items.append(t)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:list(pool.map(bench,enumerate(items)))

