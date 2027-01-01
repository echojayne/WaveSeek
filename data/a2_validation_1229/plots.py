from analysis_a2 import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,PowerNorm,LogNorm
from matplotlib.ticker import PercentFormatter
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter
import matplotlib.font_manager as fm
from PIL import Image
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(font)
mpl.rcParams.update({'font.family':[fm.FontProperties(fname=font).get_name(),'DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','text.color':'#163344','axes.labelcolor':'#284454','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bfd0d9','xtick.color':'#466071','ytick.color':'#466071','xtick.labelsize':10,'ytick.labelsize':10,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
ink='#13354a';teal='#007e79';blue='#2c669c';org='#c95627';gold='#ed9926';mut='#637c8b';red='#aa3650'
P=D/'img';P.mkdir(exist_ok=True)
def title(f,text,sub):
    f.text(.04,.955,text,ha='left',va='top',fontsize=18,weight='bold',color=ink)
    f.text(.04,.87,sub,ha='left',va='top',fontsize=11,color=mut)
def savefig(f,name):
    f.savefig(P/(name+'.png'),dpi=195)
    f.savefig(P/(name+'.pdf'))
    plt.close(f)
def grid(a,axis='y'):a.grid(True,axis=axis,lw=.75,color='#e5ecef')
def vals(k):return np.array([float(z[k]) for z in data])
def normfig(name,sub,n=3):
    f,ax=plt.subplots(1,n,figsize=(12.4,5.0));f.subplots_adjust(left=.071,right=.97,top=.69,bottom=.17,wspace=.38)
    title(f,name,sub);return f,ax
data=read('power')
fig,ax=normfig('01   世界模型能否预测双天线扫角时的功率变化？','以真实源位置和最近高度节点查询模型。左、中按关键帧去均值，颜色越深表示样本越多。右图只用此前关键帧估计常量偏移。')
for i,ch in enumerate('AB'):
    mask=np.array([r['channel']==ch for r in data]);x=vals('centered_mu')[mask];y=vals('centered_y')[mask]
    c=[teal,blue][i];a=ax[i];a.set_title(f'RF-{ch}     r = {np.corrcoef(x,y)[0,1]:.3f}',loc='left',pad=11)
    a.hexbin(x,y,gridsize=42,extent=(-24,16,-24,16),mincnt=1,cmap=LinearSegmentedColormap.from_list('bins',['#d8ebf0',c,ink]),norm=LogNorm(1,200))
    a.plot([-24,16],[-24,16],ls='--',lw=1.2,color=org);a.set(xlim=(-24,16),ylim=(-24,16),xticks=[-20,-10,0,10],yticks=[-20,-10,0,10],xlabel='预测变化 (dB)',ylabel='观测变化 (dB)')
a=ax[2];x=vals('sigma');y=abs(vals('causal_error'));k=np.where(np.isfinite(y))[0];b=np.array_split(k[x[k].argsort()],5)
a.set_title('按预测尺度 σ 等频分组',loc='left',pad=11);grid(a)
for v,col,lab in [(x,blue,'平均 σ'),(y,org,'平均绝对误差')]:
    m=[v[r].mean() for r in b];a.plot(range(5),m,'o-',lw=2.2,c=col,label=lab)
    for i,p in enumerate(m):a.text(i,p+(.65 if col==blue else -.75),f'{p:.1f}',ha='center',va='center',color=col,fontsize=10)
a.set(xlim=(-.35,4.35),ylim=(0,18),xticks=range(5),xticklabels=['低','2','3','4','高'],xlabel='预测尺度分组 · 每组 3,440 个观测',ylabel='dB');a.legend(frameon=False,loc='upper left',fontsize=9,ncol=2,handlelength=1.2,columnspacing=.8)
savefig(fig,'01_power')
fig,ax=normfig('02   后验随观测收敛，近似信息增益能否排对顺序？','前两图对 192 条轨迹等权，末次规划的时刻因任务而异。右图用模型内部的蒙特卡洛互信息检查 498 组候选、3,224 个动作。')
t=read('snap');end=read('checks')
errors=[np.array([float(z['err']) for z in t if float(z['t'])==sec]) for sec in [2.25,9,18]]+[np.array([float(z['errend']) for z in end])]
mass=[np.array([float(z['p']) for z in t if float(z['t'])==sec]) for sec in [2.25,9,18]]+[np.array([float(z['massend']) for z in end])]
for i,(v,lab) in enumerate([(errors,'主峰到真实源的距离 (m)'),(mass,'真源 1 m 内的后验质量')]):
    a=ax[i];grid(a);a.set_title(lab,loc='left',pad=10)
    if not i:
        med=np.median(v,axis=1);l,h=np.percentile(v,[25,75],axis=1)
        a.fill_between(range(4),l,h,color=blue,alpha=.14,label='四分位范围');a.plot(range(4),med,'o-',lw=2.5,color=blue,label='中位数')
        for j,m in enumerate(med):a.text(j,m+.4,f'{m:.2f}',ha='center',c=blue,weight='bold')
        a.set_ylim(0,max(h)*1.22);a.legend(frameon=False,loc='upper right',fontsize=9)
    else:
        means=np.mean(v,axis=1);a.bar(range(4),means,color=teal,width=.6)
        for j,m in enumerate(means):a.text(j,m+.025,f'{m:.1%}',ha='center',c=teal,weight='bold')
        a.set_ylim(0,.81);a.yaxis.set_major_formatter(PercentFormatter(1,0));a.text(.03,.94,'轨迹均值',transform=a.transAxes,va='top',c=mut)
    a.set(xticks=range(4),xticklabels=['2.27 s','9 s','18 s','末次'],xlim=(-.45,3.45),xlabel='规划时刻')
a=ax[2];v=read('eig');x=np.concatenate([np.fromstring(z['eigs' if 'eigs' in z else 'fast'],sep=' ') for z in v]);y=np.concatenate([np.fromstring(z['mc'],sep=' ') for z in v])
a.scatter(x,y,c=teal,s=7,alpha=.16,edgecolor='none',rasterized=True);grid(a,'both')
a.plot([0,max(x)],[0,max(x)],'--',lw=1,color=org);a.set_title('动作评分 · 首选一致 89.8%',loc='left',pad=10)
a.set(xlabel='快速 EIG (nat)',ylabel='蒙特卡洛互信息 (nat)',xlim=(-.05,x.max()*1.05),ylim=(-.05,y.max()*1.1))
savefig(fig,'02_posterior')
fig,ax=normfig('03   停机分数能否分开最后一米？','使用封版原始轨迹。左图只计里程与视角均达标的规划时刻。右图比较同一任务内首次达标时的位置和最终决策。',2)
fig.subplots_adjust(wspace=.28,left=.08,right=.96)
a=ax[0];v=read('stops');hi=np.array([[float(r['d']),float(r['q'])] for r in v if int(r['eligible'])]);q=[hi[(hi[:,0]>i)&(hi[:,0]<=j),1] for i,j in [(0,.5),(.5,.75),(.75,1),(1,2),(2,4),(4,999)]]
bp=a.boxplot(q,showfliers=False,whis=(10,90),patch_artist=True,widths=.54,medianprops={'color':ink,'linewidth':2},boxprops={'edgecolor':teal},capprops={'color':mut},whiskerprops={'color':mut})
for i,b in enumerate(bp['boxes']):b.set_facecolor('#9fded4' if i<3 else '#cfdee9')
a.axhline(.69,c=org,ls='--',lw=1.3);a.text(6.47,.72,'阈值 0.69',ha='right',color=org)
a.set_title('分数分布 · 箱须为第 10 至 90 百分位',loc='left');a.set(ylim=(-.04,1.04),ylabel='联合停机分数 q',xlabel='真实可通行距离 (m)    /    下行为规划点数',xticks=np.arange(1,7),xticklabels=[s+'\n'+str(len(v)) for s,v in zip(['0–0.5','0.5–0.75','0.75–1','1–2','2–4','>4'],q)])
grid(a)
a=ax[1];v=read('events');cnt=np.zeros((3,3),int)
for r in v:
    i=2 if r['trigger']=='False' else int(float(r['d_first'])>1)
    j=2 if r['stop']=='False' else int(float(r['d_end'])>1);cnt[i,j]+=1
a.set_title('首次同时达标  →  最终结果（任务数）',loc='left',pad=11)
a.set(xlim=(0,3),ylim=(3,0),xticks=[.5,1.5,2.5],yticks=[.5,1.5,2.5],xticklabels=['成功','误停','超时'],yticklabels=['首次 ≤1 m','首次 >1 m','从未达标'])
for i,j in np.ndindex(3,3):
    col=[teal,org,blue][j];n=cnt[i,j];a.add_patch(Rectangle((j+.025,i+.03),.95,.94,color=col,alpha=.05+.85*np.log1p(n)/np.log(151)))
    a.text(j+.5,i+.5,str(n),ha='center',va='center',color='white' if n>24 else ink,fontsize=18,weight='bold')
a.spines[['left','bottom']].set_visible(False);a.tick_params(length=0)
print(cnt);savefig(fig,'03_stop')

