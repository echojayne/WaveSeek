from analysis_a2 import *
from scipy.ndimage import gaussian_filter
import zlib,base64,hashlib
records={}
for f in sorted((D/'traces').glob('*_[0-3].npz')):
 z=np.load(f);x=z['tr'];q=z['tick'];tx=z['tx'];m=json.loads(z['meta'].item())
 post=gaussian_filter(z['post'],sigma=(0,2,2))
 post=(15*(post/post.max(axis=(1,2),keepdims=True).clip(1e-10))**.56).round().clip(0,255).astype('uint8')
 tr=np.c_[x[:,[0,1,2,5,6,7,8,9]],q[:,[5,6]],x[:,14],q[:,[10,15]]]
 assert np.isfinite(tr).all() and np.isfinite(post).all()
 records[f.stem]=dict(s=m['suite'],status='成功' if m['sr_stop'] else ('误停' if m['stopped'] else ('碰撞超时' if m['collisions'] else '超时')),seg=z['segments'].astype(float).round(3).tolist(),boxes=z['boxes'].round(3).tolist(),tx=tx[:2].round(4).tolist(),dims=z['dims'].tolist(),tr=tr.round(5).tolist(),start=m['robot_start'][:2],final=m['geo_exact'],time=m['sim_t_s'],p=base64.b64encode(zlib.compress((post[:,::2,::2].reshape(len(x),1250,2)[:,:,0]*16+post[:,::2,::2].reshape(len(x),1250,2)[:,:,1]).tobytes(),6)).decode())
assert len(records)==192
(D/'viewer.json').write_text(json.dumps(records,ensure_ascii=False,separators=(',',':'),allow_nan=False))
