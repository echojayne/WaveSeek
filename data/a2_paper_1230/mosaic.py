from graphics import *
from matplotlib.patches import Circle
bids=[1,3,4,7,9,11,13,15,17,20,22,25]
chosen=['Ly-RSS','PIRL-WIN','IPP-Net',A]
colors=[org,blue,'#915b99',teal]
def build():
    data=collect()
    panels=[];rows=[]
    for i in bids:
        k='B%02d_2'%i
        z=np.load(D.parent/'a2_validation_1229/traces'/(k+'.npz'))
        a=meta(D/'mosaic'/(k+'.npz'));orig=data[A][k]
        assert orig['difficulty']=='nlos'
        check(a,orig)
        panel=dict(id=k,tx=a['tx_pose'][:2],start=a['robot_start'][:2],segments=z['segments'].tolist(),dims=z['dims'].tolist(),boxes=z['boxes'].tolist(),methods={})
        for name in chosen:
            r=data[name][k] if name!=A else a
            panel['methods'][name]=dict(xy=r['traj_xy'],sr=r['sr_stop'],fs=r['false_stop'],distance=r['geo_final_dist_m'])
            rows.append(dict(id=k,method=name,sr=int(r['sr_stop']),fs=int(r['false_stop']),d=r['geo_final_dist_m'],spl=r['spl'],archive_sr=int(data[name][k]['sr_stop']),archive_d=data[name][k]['geo_final_dist_m']))
        panels.append(panel)
    (D/'mosaic.json').write_text(json.dumps(panels,separators=(',',':')))
    save('mosaic',rows)
    print('new, old',[(r['id'],r['sr'],r['archive_sr'],r['d'],r['archive_d']) for r in rows if r['method']==A])
def draw():
    panels=json.loads((D/'mosaic.json').read_text())
    f,ax=plt.subplots(3,4,figsize=(14.4,11.9));f.subplots_adjust(left=.02,right=.98,bottom=.034,top=.851,hspace=.24,wspace=.07)
    title(f,'同一起点、同一信号源，四种方法如何绕行？','沿用原报告的 12 栋外部建筑，各取第一个非视距任务。标题标出 A2 的结局与终点可通行距离。底图仅用于展示。')
    lines=[Line2D([0],[0],color=c,lw=3 if n==A else 2,ls=s,label=n) for n,c,s in zip(chosen,colors,['-','--',':','-'])]
    for marker,c,label in [('s',ink,'起点'),('*','#c31b46','真源'),('o',ink,'成功'),('X',ink,'误停'),('^',ink,'超时')]:
        lines.append(Line2D([0],[0],color=c,lw=0,marker=marker,ms=11 if marker=='*' else 7,label=label))
    f.legend(handles=lines,frameon=False,ncol=len(lines),loc='upper center',bbox_to_anchor=(.5,.911),columnspacing=1.75,handlelength=2)
    for v,a in zip(panels,ax.flat):
        w,h=v['dims'];a.set(xlim=(-.4,w+.4),ylim=(-.4,h+.4),aspect='equal');a.axis('off')
        a.add_patch(Rectangle((0,0),w,h,facecolor='#f4f7fa',lw=0))
        for x,y,dx,dy in v['boxes']:a.add_patch(Rectangle((x-dx/2,y-dy/2),dx,dy,facecolor='#b8cbd0',lw=0))
        for x,y,x1,y1 in v['segments']:a.plot([x,x1],[y,y1],lw=1.2,c='#677e8b')
        for i,(n,c,s) in enumerate(zip(chosen,colors,['-','--',':','-'])):
            z=v['methods'][n];xx,yy=np.array(z['xy']).T
            a.plot(xx,yy,color=c,lw=2 if i==3 else 1.65,ls=s,alpha=.94)
            a.plot(xx[-1],yy[-1],color=c,marker='o' if z['sr'] else ('X' if z['fs'] else '^'),mec='white',mew=.7,ms=7,zorder=6+i)
        a.plot(*v['start'],'s',color=ink,ms=6,mec='white',mew=.8,zorder=10)
        a.plot(*v['tx'],'*',color='#cc1742',ms=13,mec='white',mew=.6,zorder=11)
        z=v['methods'][A];status='成功' if z['sr'] else ('误停' if z['fs'] else '超时')
        a.set_title(v['id']+'    '+status+'   %.2f m'%z['distance'],c=teal if z['sr'] else red,pad=5,fontsize=12)
        a.plot([.2,1.2],[-.19,-.19],lw=1.5,color=ink);a.text(1.35,-.19,'1 m',va='center',fontsize=8,c=ink)
    savefig(f,'mosaic')
if __name__=='__main__':
    if not (D/'mosaic.json').exists():build()
    draw()
