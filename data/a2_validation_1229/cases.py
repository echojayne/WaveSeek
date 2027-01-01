from analysis_a2 import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
import matplotlib.font_manager as fm
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(font)
mpl.rcParams.update({'font.family':[fm.FontProperties(fname=font).get_name(),'DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.titlesize':13,'text.color':'#163344','axes.labelcolor':'#284454','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bfd0d9','xtick.color':'#466071','ytick.color':'#466071','axes.axisbelow':True,'pdf.fonttype':42})
ink='#143549';blue='#1063a4';orange='#d44b1e';teal='#008576';purple='#7744bc'
P=D/'img';P.mkdir(exist_ok=True)
def mapplot(a,z,ii):
    w,h=z['dims'];x=z['tr'];tx=z['tx'];m=json.loads(z['meta'].item())
    xy=np.vstack((m['robot_start'][:2],x[:ii+1,1:3]))
    a.set(xlim=(-.25,w+.25),ylim=(-.25,h+.25),aspect='equal')
    a.set_axis_off()
    a.add_patch(Rectangle((0,0),w,h,fc='#f1f5f7',ec='#b9cbd6',lw=1.1,zorder=-3))
    p=gaussian_filter(z['post'][ii],2)
    img=np.zeros((*p.shape,4));img[:,:,:3]=[1.,.51,.035];img[:,:,3]=np.clip((p/p.max())**.56,0,.98)
    a.imshow(img.transpose(1,0,2),origin='lower',extent=[0,16,0,16],interpolation='bilinear',zorder=-2)
    for ox,oy,sx,sy in z['boxes']:a.add_patch(Rectangle((ox-sx/2,oy-sy/2),sx,sy,facecolor='#8fa3ae',edgecolor='none'))
    a.add_collection(LineCollection(z['segments'].reshape(-1,2,2),colors='#506879',linewidths=1.05))
    a.plot(*xy.T,c='white',lw=4.0,zorder=4);a.plot(*xy.T,c=blue,lw=2.2,zorder=5)
    a.scatter(*xy[0],s=36,marker='s',color=ink,edgecolor='white',lw=.9,zorder=6)
    a.scatter(*tx[:2],marker='*',s=195,c='#cf2440',edgecolor='white',lw=.8,zorder=7)
    a.scatter(*x[ii,5:7],s=75,marker='x',color='white',lw=3.7,zorder=8)
    a.scatter(*x[ii,5:7],s=75,marker='x',color=purple,lw=2,zorder=9)
    a.scatter(*xy[-1],s=75,facecolor='none',edgecolor=blue,lw=2,zorder=10)
    a.text(.5,-.018,f"{x[ii,0]:.1f} s   ·   峰误差 {x[ii,8]:.2f} m",ha='center',va='top',transform=a.transAxes,fontsize=10)
def page(samples,title,file):
    f=plt.figure(figsize=(13.8,10.2))
    f.text(.03,.975,title,fontsize=18,weight='bold',va='top')
    f.text(.03,.931,'底图为仿真障碍真值，橙色为平滑后验（每帧独立归一化）。蓝线连接机器人实际位置。曲线按规划时刻采样。',color='#4d697a')
    labels=[('s',ink,'起点'),('*','#cf2440','真实源'),('x',purple,'估计主峰'),('o',blue,'机器人'),('line',blue,'可通行距离'),('line',teal,'停机分数 q'),('dash',orange,'阈值 0.69')]
    f.legend(handles=[Line2D([0],[0],label=l,color=c,linestyle='--' if m=='dash' else '-' if m=='line' else 'none',marker=m if m not in ['line','dash'] else None,ms=9 if m!='*' else 13,mfc='none' if m=='o' else c,mew=1.6) for m,c,l in labels],loc='upper center',ncol=7,bbox_to_anchor=(.5,.919),frameon=False,fontsize=11)
    for row,(key,label) in enumerate(samples):
        z=np.load(D/'traces'/(key+'.npz'));x=z['tr'];t=z['tick'];m=json.loads(z['meta'].item());y=.815-row*.275
        f.text(.032,y+.015,f'{key}     {label}',weight='bold',fontsize=13)
        f.text(.635,y+.015,f"终点 {m['geo_exact']:.2f} m    /    里程 {m['wheel_dist_m']:.1f} m    /    {m['sim_t_s']:.1f} s",color=ink,fontsize=11)
        f.add_artist(Line2D([.03,.97],[y+.006]*2,transform=f.transFigure,c='#d9e4e9',lw=.9))
        for col,i in enumerate([0,len(x)//2,len(x)-1]):
            a=f.add_axes([.025+col*.193,y-.199,.185,.192]);mapplot(a,z,i)
        a=f.add_axes([.639,y-.187,.288,.164]);b=a.twinx()
        a.axhspan(0,1,color=blue,alpha=.07);a.grid(axis='y',color='#dce6ec',lw=.75)
        a.plot(t[:,0],x[:,7],lw=2,c=blue);b.plot(t[:,0],t[:,5],c=teal,lw=1.85)
        b.axhline(.69,c=orange,ls='--',lw=1.2);a.set(xlim=(0,m['sim_t_s']+.5),ylim=(0,max(4,1.1*x[:,7].max())),xlabel='时间 (s)')
        a.tick_params(axis='y',colors=blue,labelsize=9);a.tick_params(axis='x',labelsize=9)
        a.set_ylabel('距离 (m)',c=blue,fontsize=10,labelpad=1)
        b.set_ylim(-.01,1.03);b.set_yticks([0,.5,1]);b.tick_params(colors=teal,labelsize=9);b.set_ylabel('q',color=teal,labelpad=1)
        a.xaxis.labelpad=0
    f.savefig(P/(file+'.png'),dpi=180);f.savefig(P/(file+'.pdf'));plt.close(f)
page([('R043_1','标准房间 · L 形走廊'),('R153_2','复杂房间 · 分叉与死路'),('B09_3','外部建筑 · ICASSP B09')],'04   成功轨迹   /   定位、接近与自主停机','04_success')
page([('B21_2','远处误停 · 后验集中在错误位置'),('B02_2','近源超时 · 最长连续达标 3 次'),('R153_3','复杂房间超时 · 记录到碰撞')],'05   失败轨迹   /   假峰、漏停与受阻','05_failure')
