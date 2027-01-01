import numpy as np,sys,csv,zlib,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'simple_range_1229'))
import run_simple as rs
from run_simple import e,wm
from native.em_geometry_omni import trace_rays_dda_fast
from sim.procedural_rooms import _count_walls_crossed
def one(f):
    z=np.load(f);rows=[];variant=[]
    task=f.stem;spec=e.generate_procedural_room(int(task[1:4]));rf=z['rf'];tr=z['track'];maps=z['maps']
    seed=zlib.crc32(task.replace('_','::').encode())&0xfffff
    rng=np.random.default_rng(seed)
    occ=e.LocalOccupancyMapper(spec.width_x,spec.height_y,resolution_m=.15)
    net=e.get_world_model('V3_Omni',3e9)
    for ix in (20,40,80):
        t,n,x,y=tr[ix,:4];x0=np.array([x,y])
        occ.seen=maps[ix]>0;occ.log_odds=np.where(maps[ix]>=2,2.,-1.)
        g=wm.local_occ_to_geo_grid_64(occ)
        targets=[]
        while len(targets)<128:
            u=rng.uniform([0,0],[spec.width_x,spec.height_y])
            if np.linalg.norm(u-x0)>=1. and spec.is_free(*u,radius=.10):targets.append(u)
        tx=np.asarray(targets,np.float32)
        out=trace_rays_dda_fast(np.broadcast_to(x0,tx.shape).astype(np.float32),tx,g[0],g[3],g[2],extent_m=16.)
        segs=spec.lidar_segments()
        for j,dst in enumerate(tx):
            rows.append([task,round(t),j,*x0,*dst,float(out['unk_frac'][j]),int(out['has_hit'][j]),int(_count_walls_crossed(x0,dst,segs)>0)])
        for shift in ['base','minus16','plus16','drift']:
            belief=wm.WorldModelV3OmniBelief(net,spec.width_x,spec.height_y,seed=seed)
            for dt,xx,yy,a,ca,cb,_ in rf[:int(n)]:
                v={'base':0,'minus16':-16,'plus16':16,'drift':16*dt/t-8}[shift]
                belief.add_observation(e.RFObservationRecord(t=dt,x=xx,y=yy,yaw_cw_deg=0,rf_a_world_cw_deg=a,c_a_db=ca+v,c_b_db=cb+v))
            # fixed end-of-prefix map, rebuild all retained keyframes once
            belief.update(occ,terminal_mode=False)
            w=belief.weights();k=w.argmax()
            if shift=='base':ref=w.copy();k0=k;continue
            variant.append([task,round(t),shift,abs(w-ref).sum()/2,int(k!=k0),np.linalg.norm(belief.tx_xy_global[k]-belief.tx_xy_global[k0])])
    return rows,variant
if __name__=='__main__':
    fs=sorted((D.parent/'rflidar_1229/val/V3_Omni').glob('*_[0-3].npz'));assert len(fs)==48
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as p:res=list(p.map(one,fs))
    for i,(f,k) in enumerate([('rays','id t j x y tx ty unknown pred truth'),('shift','id t shift TV changed moved')]):
        with open(D/(f+'.csv'),'w') as h:
            w=csv.writer(h);w.writerow(k.split());w.writerows(sum((v[i] for v in res),[]))
    print('ok')
