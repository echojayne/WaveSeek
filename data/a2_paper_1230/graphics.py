from stats import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(font)
mpl.rcParams.update({'font.family':[fm.FontProperties(fname=font).get_name(),'DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','text.color':'#173646','axes.labelcolor':'#284454','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.edgecolor':'#bfd0d9','xtick.color':'#466071','ytick.color':'#466071','xtick.labelsize':10,'ytick.labelsize':10,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
ink='#14364d';teal='#007970';blue='#275ea8';org='#da722a';red='#bb3e50';mut='#537283';purple='#825895';lt='#e0e9ef'
cols=dict(zip(names,['#867756',purple,org,blue,'#a35273','#8a9aa6','#549399',teal]))
styles=dict(zip(names,[':',(0,(3,1)),(0,(5,1)),'-',(0,(5,2,1,2)),(0,(3,2)),(0,(1,1)),'-']))
P=D/'img';P.mkdir(exist_ok=True)
def title(fig,head,sub):
    fig.text(.028,.966,head,fontsize=19,va='top',weight='bold')
    fig.text(.03,.966-.47/fig.get_figheight(),sub,va='top',fontsize=11,color=mut)
def savefig(f,key):
    for ext in ['.pdf','.png']:f.savefig(P/(key+ext),dpi=185)
    plt.close(f)
def clean(a,label,x,y='',axis='y'):
    a.tick_params(length=0,pad=6);a.set_title(label,loc='left',pad=11)
    a.grid(axis=axis,c=lt,lw=.8);a.set_xlabel(x,labelpad=8)
    if y:a.set_ylabel(y,labelpad=8)
def fmt(a,lim=91):
    a.set_ylim(0,lim);a.yaxis.set_major_formatter(PercentFormatter(100,0))
def budget():
    f,ax=plt.subplots(1,2,figsize=(13,5.95))
    f.subplots_adjust(left=.065,right=.973,bottom=.239,top=.735,wspace=.19)
    title(f,'采样次数与行驶距离如何限制寻源成功率？','192 场封版任务，三组等权。每条曲线累计预算内已自主停机且符合 1 m 成功标准的任务，失败任务始终保留在分母中。')
    c=read('curves')
    for a,kind,l,x in zip(ax,['rf','path'],['A    射频采样预算','B    行驶里程预算'],['双通道同步采样次数（12 Hz）','累计轮式里程（m）']):
        clean(a,l,x);fmt(a,85);a.set_yticks(range(0,81,20))
        for n in names:
            v=np.array([(float(r['x']),float(r['sr'])*100) for r in c if r['method']==n and r['kind']==kind and r['split']=='macro'])
            a.step(v[:,0],v[:,1],where='post',lw=2.9 if n==A else 1.6,ls=styles[n],color=cols[n],label=n)
        b=600 if kind=='rf' else 15
        a.set_xlim(0,780 if kind=='rf' else 30)
        a.set_xticks([0,120,240,360,480,600,720,780] if kind=='rf' else np.arange(0,31,5))
        y=v[v[:,0]==b,1][0];a.vlines(b,0,y,color=teal,ls=':',lw=1.4);a.scatter(b,y,s=46,ec='white',fc=teal,zorder=5)
        a.annotate(f'A2   {y:.1f}%',(b,y),textcoords='offset points',xytext=(-30,13),ha='right',color=teal,weight='bold',arrowprops=dict(arrowstyle='-',color=teal))
    f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.0),columnspacing=3.7,handlelength=3.1)
    savefig(f,'budget')
def forest(a,items,labels,sgn=1):
    n=len(items);a.set_ylim(-.65,n-.35);a.set_yticks(np.arange(n),labels[::-1])
    a.grid(axis='x',c=lt);a.axvline(0,color=ink,lw=1.2)
    a.tick_params(length=0)
    for j,r in enumerate(items[::-1]):
        x,l,h=[sgn*float(r['sr_'+k])*100 for k in ['delta','lo','hi']];l,h=sorted([l,h])
        if j%2==0:a.axhspan(j-.43,j+.43,color='#f1f6f8',zorder=-3)
        col=(teal if sgn>0 else red) if float(r['holm'])<.05 else mut
        a.plot([l,h],[j,j],color=col,lw=2.7,solid_capstyle='round')
        a.plot(x,j,'o',ms=8,color=col,mec='white')
        a.text(1.015,j,f'{x:+.1f}',transform=a.get_yaxis_transform(),va='center',color=col,weight='bold',fontsize=11)
        a.text(1.15,j,('<0.001' if float(r['holm'])<.001 else '%.3f'%float(r['holm'])),transform=a.get_yaxis_transform(),va='center',color=col)
    for pos,lab in [(1.015,'差值'),(1.15,'校正 p')]:a.text(pos,n-.27,lab,transform=a.get_yaxis_transform(),color=mut,fontsize=10)
    a.set_xlabel('成功率变化（百分点）',labelpad=10)
def ci():
    f=plt.figure(figsize=(12.8,5.4))
    title(f,'三类场景的表现与配对比较','左图按场景独立计算。右图为 A2 减去基线的三组等权 SR 差值，线段为逐项 95% 区间，绿色标记表示 Holm 校正后 p < 0.05。')
    a=f.add_axes([.142,.16,.245,.565]);b=f.add_axes([.583,.16,.315,.565])
    t=read('metrics');v=np.array([[100*float(next(r['sr'] for r in t if r['method']==n and r['split']==s)) for s in suites] for n in names])
    a.imshow(v,aspect='auto',cmap=mpl.colors.LinearSegmentedColormap.from_list('v',['#f1f5f5','#badfd9','#007167']),vmin=12,vmax=90)
    a.set_yticks(range(8),names);a.set_xticks(range(3),['标准','复杂','外部']);a.tick_params(length=0,pad=6)
    for (i,j),z in np.ndenumerate(v):a.text(j,i,f'{z:.1f}',ha='center',va='center',fontsize=11,c='white' if z>69 else ink,weight='bold' if i==7 else 'normal')
    a.set_title('A    场景成功率（%）',loc='left',pad=14)
    rows=[r for r in read('paired') if r['split']=='macro' and r['method']!=A]
    forest(b,rows,names[:-1]);b.set_title('B    A2 相对七种基线',loc='left',pad=14);b.set_xlim(-2,62)
    savefig(f,'paired')
def risk():
    f,ax=plt.subplots(1,2,figsize=(12.8,5.35));f.subplots_adjust(left=.065,right=.96,bottom=.16,top=.71,wspace=.2)
    title(f,'停机阈值如何改变成功与误停？','左图为 48 个验证任务逐档重跑，虚线标出封版阈值。右图为复杂房间和外部建筑的 128 个测试任务，按任务合并计数。')
    a,b=ax;v=read('threshold');x=np.array([float(r['tau']) for r in v])
    clean(a,'A    验证集闭环扫描','停机阈值 τ');a.axvline(.69,ls='--',c=mut)
    for k,label,c in [('sr','成功率',teal),('fs','误停率',red),('timeouts','超时率',blue)]:
        y=np.array([float(r[k]) for r in v])*100/(1 if k=='sr' else 48)
        a.plot(x,y,'o-',color=c,lw=2,ms=5,label=label);a.scatter(.69,y[4],c=c,ec='white',lw=1,s=85,zorder=4)
    a.set_xticks(x,['%.2f'%q for q in x]);fmt(a,90);a.legend(frameon=False,ncol=3,loc='upper left',fontsize=10)
    clean(b,'B    测试集成功率与误停率','误停率');b.set_xlim(-1,31);b.set_ylim(25,86)
    b.yaxis.set_major_formatter(PercentFormatter(100,0));b.xaxis.set_major_formatter(PercentFormatter(100,0))
    b.axvspan(-1,5,color='#eef7f2');b.axvline(5,c=mut,ls=':',lw=1)
    for r in read('metrics'):
        if r['split']!='hard_external':continue
        n=r['method'];xx=float(r['fs'])/128*100;yy=float(r['sr'])*100
        c=cols.get(n,mut)
        off={'old':(25,7),'PIRL-WIN':(34,-11),'Ly-RSS':(-23,11),'TrackerBots':(-23,-15)}.get(n,(9,0))
        b.scatter(xx,yy,color=c,s=125 if n==A else 58,edgecolors='white',zorder=4)
        b.annotate('V3-Omni' if n=='old' else n,(xx,yy),textcoords='offset points',xytext=off,color=c,ha='right' if off[0]<0 else 'left',va='center',weight='bold' if n==A else 'normal',fontsize=10,arrowprops=dict(arrowstyle='-',color=c,lw=.8) if abs(off[0])>15 else None)
    savefig(f,'risk')
def ablation():
    f=plt.figure(figsize=(12.8,5.6))
    title(f,'在相同的 88 个困难任务上，哪些改动影响成功率？','复杂房间 48 场与外部非视距 40 场。差值为变体减完整 A2，线段为逐项 95% 区间，红色标记表示 Holm 校正后 p < 0.05。')
    a=f.add_axes([.21,.16,.37,.575]);b=f.add_axes([.77,.16,.2,.575])
    rows=read('ablation_ci')[1:]
    labs=['关闭拓扑可达约束','固定源高度','改用高斯似然','固定 σ 为 5.5 dB','关闭主动规划','仅用 RF-A','换回规则停机']
    forest(a,rows,labs,-1);a.set_title('A    相对完整 A2 的成功率变化',loc='left',pad=16)
    b.set_title('B    各变体的结果',loc='left',pad=16)
    b.set_ylim(-.65,6.65);b.set_xlim(0,100);b.set_yticks([]);b.xaxis.set_major_formatter(PercentFormatter(100,0));b.tick_params(length=0)
    for j,m in enumerate(arms[::-1]):
        r=next(v for v in read('ablation') if v['method']==m and v['split']=='88')
        cur=0
        for k,col in zip(['wins','timeouts','fs'],[teal,'#b8cbd6',red]):
            w=100*int(r[k])/88;b.barh(j,w,left=cur,color=col,height=.58,label={'wins':'成功','timeouts':'超时','fs':'误停'}[k] if not j else None)
            if w>=12:b.text(cur+w/2,j,r[k],ha='center',va='center',color=ink if k=='timeouts' else 'white',fontsize=10)
            cur+=w
        assert abs(cur-100)<1e-6
    b.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.08),columnspacing=1,handlelength=1,fontsize=10)
    savefig(f,'ablation')
def latency():
    f=plt.figure(figsize=(12.8,5.15));title(f,'同一台服务器上的规划耗时与模型体积','12 个配对任务，单线程 CPU 推理。先逐任务计算每步规划耗时的 P95，再取中位数。文件大小只统计加载的 ONNX 权重。')
    a=f.add_axes([.137,.16,.415,.545]);b=f.add_axes([.655,.16,.28,.545])
    t=read('latency')[::-1];a.set_yticks(range(len(t)),[r['method'] for r in t]);b.set_yticks([])
    for j,r in enumerate(t):
        c=teal if j==0 else '#587b97'
        for ax,k in [(a,'p95'),(b,'MiB')]:
            y=float(r[k]);ax.barh(j,y,color=c,height=.63)
            ax.text(y+ax.get_xlim()[1]*.017,j,f'{y:.1f}' if y else '无 ONNX',fontsize=10,va='center',c=c)
    for ax,k,tit,lab in [(a,'p95','A    规划耗时','毫秒 / 规划步'),(b,'MiB','B    模型文件','MiB')]:
        ax.set_ylim(-.6,7.6);ax.set_xlim(0,max(float(r[k]) for r in t)*1.18);clean(ax,tit,lab,axis='x')
    savefig(f,'latency')
if __name__=='__main__':
    for k in sys.argv[1:]:globals()[k]()

