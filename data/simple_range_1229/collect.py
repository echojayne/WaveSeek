"""Instrument a copy in memory only. Run at the rf-world-model root."""
import os, inspect, time, multiprocessing as mp, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import scripts.eval_ieee_cl_benchmark as e
from control.invariant_likelihood import posterior_hit_metrics
OUT=Path(__file__).resolve().parent
e.CACHE_DIR=OUT/'cache'
e.posterior_hit_metrics=posterior_hit_metrics
e.TRACES=OUT/'traces'
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=inspect.getsource(e.run_single_episode)
s=replace(s,'    assert_omni_engine(eng)','    readings, ticks = [], []\n    assert_omni_engine(eng)')
s=replace(s,'            if belief_b3 is not None:\n                belief_b3.add_observation(rec)','''            readings.append([t,est_x,est_y,obs_world_cw,rec.c_a_db,rec.c_b_db,st.wheel_dist_m])
            if belief_b3 is not None:
                belief_b3.add_observation(rec)''')
s=replace(s,'                    cal_speed_cap = c_dir["speed_cap_mps"]','''                    cal_speed_cap = c_dir["speed_cap_mps"]
                    pm2 = posterior_hit_metrics(px_p, py_p, w_p, (est_x,est_y))
                    ticks.append([t, est_x, est_y, st.wheel_dist_m, len(readings), c_dir["q_t"], c_dir["p_hit"], pm2["p_05"], c_dir["exp_d"], c_dir["d_mode"], c_dir["n_views"], *mode_xy, pm2["r90_m"], d_geo_now, collisions, c_dir["state"]=="STOP"])''')
s=replace(s,'    return out','''    name = TRACES / (out["cluster_id"]+"_"+str(out["ep_idx"])+".npz")
    np.savez_compressed(name.with_suffix(".tmp.npz"),rf=readings,tick=ticks,meta=json.dumps(out))
    name.with_suffix(".tmp.npz").replace(name)
    return out''')
exec(compile(s,'instrumented','exec'),vars(e))
def run(task):
    import drjit as dr
    dr.set_thread_count(1)
    task.update(rf_b_offset_db=0.,calib_path=str(e.ROOT/'data/ieee_cl_results_eqgain/val12_stopping_calibration.json'))
    start=time.time()
    key,recs=e._worker_run_room_task(task)
    print(key,len(recs),round(time.time()-start,2),flush=True)
if __name__=='__main__':
    e.STD_16_IDS=list(range(34,40))+list(range(142,148))
    tasks=e.build_suite_tasks('proc_std64',['V3_Omni'])
    for t in tasks:t['suite']='val12'
    e.STD_16_IDS=list(range(40,56))
    for k in ['proc_std64','proc_hard48','icassp_30']:tasks+=e.build_suite_tasks(k,['V3_Omni'])
    todo=[]
    for t in tasks:
        if all((e.TRACES/(t["cluster_id"]+"_"+str(x["ep_idx"])+".npz")).exists() for x in t['episodes']):continue
        todo.append(t)
    print('tasks',len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]),mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(run,todo))
