from analysis_a2 import *
from sim.procedural_rooms import generate_procedural_room
from sim.lidar_sim import LocalOccupancyMapper
from control.active_rf_lidar_tracker import LidarGridNavigator
import native.em_geometry_omni as ng
from scipy.ndimage import binary_dilation,distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import control.active_rf_lidar_tracker as ar
old=ar.astar_grid_fast
def store(b,c,s,g):
    global info
    info=b.copy(),c.copy(),s,g
    return old(b,c,s,g)
ar.astar_grid_fast=store
def ref(b,c,s):
    nx,ny=c.shape
    src=np.arange(nx*ny).reshape(nx,ny);r=[];k=[];u=[]
    for dx in [-1,0,1]:
        for dy in [-1,0,1]:
            if not(dx or dy):continue
            edge=(~b)&np.roll(~b,(-dx,-dy),(0,1))
            x,y=np.where(edge);a=x+dx;v=y+dy
            ok=(a>=0)&(a<nx)&(v>=0)&(v<ny)
            r.extend(src[x[ok],y[ok]]);k.extend(src[a[ok],v[ok]])
            u.extend(np.hypot(dx,dy)+2.5*np.maximum(0,.7-c[a[ok],v[ok]]))
    mat=csr_matrix((u,(r,k)),shape=(nx*ny,)*2)
    return dijkstra(mat,indices=src[s],directed=True).reshape(c.shape)
def main():
    rows=[];nav=LidarGridNavigator(safety_radius_m=.38)
    for f in sorted((D.parent/'rflidar_1229/val/V3_Omni').glob('*_[0123].npz')):
        z=np.load(f);spec=generate_procedural_room(int(f.stem[1:4]))
        m=LocalOccupancyMapper(spec.width_x,spec.height_y,resolution_m=.15)
        for ix in (20,40,80):
            a=z['maps'][ix];m.seen=a>0;m.log_odds=np.where(a>=2,2.,-1.)
            tr=z['track'][ix];x,y=tr[2:4]
            for j,ang in enumerate(np.arange(8)*np.pi/4):
                goal=(np.clip(x+4*np.cos(ang),.25,spec.width_x-.25),np.clip(y+4*np.sin(ang),.25,spec.height_y-.25))
                path=nav.plan_path(m,(x,y),goal)
                b,c,s,g=info
                if not j:cost=ref(b,c,s)
                route=np.array([m.world_to_grid(*xy) for xy in path])
                valid=(route[0]==s).all() and (route[-1]==g).all() and not np.any(b[tuple(route.T)]) and np.all(np.abs(np.diff(route,axis=0))<=1)
                length=np.linalg.norm(np.diff(route,axis=0),axis=1).sum()
                val=length+np.maximum(.70-c[tuple(route[1:].T)],0).sum()*2.5
                rows.append([f.stem,int(round(tr[0])),j,int(m.world_to_grid(*goal)!=g),int(valid),len(path),val,cost[g],val-cost[g]])
    save('astar','id t index projected valid nodes cost reference excess',rows)
    a=np.array([r[3:] for r in rows]);print(len(a),a[:,:2].sum(0),sum(a[:,2]>1),sum(abs(a[:,-1])<.001),np.max(abs(a[:,-1])))
if __name__=='__main__':main()
