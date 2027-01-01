import sys,os,collections,csv,hashlib,json,math
from pathlib import Path
sys.path.insert(0,'figure/scripts')
import plot_figure as pf
from matplotlib import pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MaxNLocator,NullLocator,LogLocator
from matplotlib.colors import LinearSegmentedColormap,LogNorm
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch,Rectangle,FancyBboxPatch,FancyArrowPatch,Circle,Polygon
from scipy.ndimage import gaussian_filter
import numpy as np
out=Path('art');out.mkdir(exist_ok=True)
data=Path('data');data.mkdir(exist_ok=True)
style=pf.load_json(pf.DEFAULT_STYLE);font,family=pf.configure_font(style,pf.DEFAULT_STYLE)
plt.rcParams.update({'text.color':'#263441','axes.labelcolor':'#263441','axes.edgecolor':'#7b838b','axes.linewidth':.8,'axes.axisbelow':True,'grid.color':'#657483','xtick.color':'#36434f','ytick.color':'#36434f','xtick.minor.size':1.35,'ytick.minor.size':1.35,'xtick.minor.width':.36,'ytick.minor.width':.36,'xtick.labelsize':10.5,'ytick.labelsize':10.5,'axes.labelsize':11.5,'legend.fontsize':11.5,'pdf.fonttype':42})
M=['TrackerBots','Ly-RSS','PIRL-WIN','RadioUNet-C','IPP-Net','TransPathNet','WaveSeek']
W=M[-1];slots=[0,2,1,3,11,15,6]
style['method_styles']={m:dict(slot=k,label=m) for m,k in zip(M,slots)}
sty=pf.build_method_styles([dict(methods=M)],{},style)
for m,v in sty.items():v['linewidth']=2.4 if m==W else 1.65;v['markersize']=6.6 if m==W else 5.6
ink,blue,orange,green,red,gray,teal,gold=[s['color'] for s in style['style_slots'][:8]]
purple=style['style_slots'][15]['color']; bg='#f4f6f7'
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(n):return list(csv.DictReader((data/(n+'.csv')).open(encoding='utf-8-sig')))
def file(n,rows):
 with (data/(n+'.csv')).open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def vals(rows,key):return np.array([float(q[key]) for q in rows])
def grid(a,d='both'):
 for k in ('x','y'):
  if d not in [k,'both']:continue
  ax=getattr(a,k+'axis')
  ax.set_minor_locator(AutoMinorLocator(10) if ax.get_scale()=='linear' else LogLocator(base=10,subs=np.arange(1,10)*.1))
  ax.grid(True,which='major',lw=.55,alpha=.25);ax.grid(True,which='minor',lw=.35,alpha=.12)
 a.tick_params(labelsize=10)
def panel(a,i,text,y=-.24,size=12):
 a.text(.5,y,f'({pf.panel_code(i)}) '+text,transform=a.transAxes,va='top',ha='center',fontsize=size)
def key(m):return Line2D([],[],**sty[m])
def sym(c,t,m='o',l='none',ms=7):
 return Line2D([],[],color=c,label=t,marker=m,linestyle=l,ms=ms,lw=2)
def legend(f,hs,n=None,sz=11,y=.002):
 f.legend(handles=hs,loc='lower center',bbox_to_anchor=(.5,y),frameon=False,ncol=n or len(hs),columnspacing=1.25,handlelength=2,fontsize=sz)
def finish(f,k,layout,descs,sources,methods=(),kind='composite'):
 global out
 l=pf.parse_layout(layout)
 assert len(descs)==l[0]*l[1]
 stem=f'WaveSeek_{k:02d}'
 cfg=dict(layout=layout,kind=kind,panels=[dict(id=pf.panel_code(i),description=d) for i,d in enumerate(descs)],methods=list(methods),method_style_slots=dict(zip(M,slots)),dpi=270)
 if k in (2,5):cfg.update(line_config)
 path=out/(stem+'.json');path.write_text(json.dumps(cfg,indent=2))
 rec=dict(figure=k,layout=layout,renderer='figure/scripts/plot_figure.py + draw.py',font_family=family,font_sha256=h(font),style_sha256=h(pf.DEFAULT_STYLE),sources={p:h(data/p) for p in sources},config_sha256=h(path))
 paths=pf.save_figure(f,out,stem,270)
 rec['outputs']={p.name:h(p) for p in paths}
 (out/(stem+'.metadata.json')).write_text(json.dumps(rec,indent=2))
 print(stem,flush=True)
def pair(w=11.4,height=4.6,b=.36):
 f,ax=plt.subplots(1,2,figsize=(w,height));f.subplots_adjust(left=.075,right=.98,top=.965,bottom=b,wspace=.25);return f,ax
def line(k):
 global line_config
 if k==2:
  fields=['rf','path'];ds=['RF sampling budget','Travel budget'];xs=['Dual-channel samples','Distance traveled (m)'];ys=['SR at 1 m (%)']*2;ms=M;lim=[[0,780],[0,30]];fname='curves'
 else:
  fields=['sr','fs'];ds=['Successful stops','False stops'];xs=['Evaluation radius (m)']*2;ys=['Success rate (%)','False-stop rate (%)'];ms=[M[1],M[2],W];lim=[[.1,1.5]]*2;fname='radii'
 rec=[]
 for q in read(fname):
  if q['method'] not in ms:continue
  for u in fields:
   if k==2 and (q['kind']!=u or q['split']!='macro'):continue
   rec.append(dict(metric=u,method=q['method'],x=q['x' if k==2 else 'radius'],y=float(q['sr' if k==2 else u])*100))
 file('line'+str(k),rec)
 panels=[dict(id=u,description=ds[i],methods=ms,filters={'metric':u},x_label=xs[i],y_label=ys[i],xlim=lim[i],ylim=[0,86 if k==2 else 95]) for i,u in enumerate(fields)]
 line_config=dict(panels=panels,labels={m:m for m in ms},legend_ncol=4 if k==2 else 3)
 pf.validate_config(line_config);f,ax=pair(b=.405 if k==2 else .338)
 style['figure']['caption_y_with_xlabel']=-.285 if k==2 else -.24
 for j,(a,p) in enumerate(zip(ax,panels)):
  lines,_=pf.draw_panel(a,rec,p,j,line_config,style,sty)
  for i,ll in enumerate(lines):
   ll.set_drawstyle('steps-post');n=len(ll.get_xdata());ll.set_markevery((i*max(1,n//75),max(1,n//10)))
  if k==2:
   a.set_xticks([0,120,240,360,480,600,720,780] if not j else range(0,31,5))
   x=600 if not j else 15;y=next(r['y'] for r in rec if r['metric']==fields[j] and r['method']==W and float(r['x'])==x)
   a.vlines(x,0,y,color=teal,lw=1,ls=':');a.annotate(f'{y:.1f}%',xy=(x,y),xytext=(-35,12),textcoords='offset points',ha='right',color=teal,arrowprops=dict(arrowstyle='-',color=teal))
  else:
   a.set_xticks([.1,.25,.5,.75,1,1.25,1.5])
   for x in [.5,.75,1]:a.axvline(x,color=ink,lw=1,ls=':',alpha=.65)
 legend(f,[key(m) for m in ms],line_config['legend_ncol'])
 finish(f,k,'1x2',ds,[fname+'.csv','line'+str(k)+'.csv'],ms,'step')
def latency():
 r=read('latency');assert [q['method'] for q in r]==M
 f,ax=pair(b=.34);f.subplots_adjust(left=.14,wspace=.16,right=.99)
 ds=['Planning latency','ONNX model size']
 for i,a in enumerate(ax):
  v=vals(r,['p95','MiB'][i]);grid(a,'x');a.set_xlim(-max(v)*.022,max(v)*1.24);a.set_yticks(range(7),M if not i else ['']*7);a.set_ylim(6.55,-.55)
  for j,(m,y) in enumerate(zip(M,v)):
   c=sty[m]['color']
   a.barh(j,y,height=.54,color=c,alpha=.86)
   a.plot(y,j,**sty[m]);a.text(y+max(v)*.04,j,f'{y:.1f}' if y else 'No ONNX',va='center',fontsize=10.5,c=c)
  a.set_xlabel(['Median task P95 (ms / step)','Weights (MiB)'][i]);panel(a,i,ds[i],-.245)
 legend(f,[key(m) for m in M],7,10)
 finish(f,3,'1x2',ds,['latency.csv'],M)
def efficiency():
 r=read('efficiency')
 f,a=plt.subplots(figsize=(10.8,5.35));f.subplots_adjust(left=.084,right=.98,top=.97,bottom=.355)
 a.set_xscale('log');grid(a);a.set(xlim=(3.25,580),ylim=(23,90),xlabel='Planning efficiency (steps / s, log scale)',ylabel='SR at 1 m (%)')
 from matplotlib.ticker import NullFormatter; a.xaxis.set_minor_formatter(NullFormatter());ts=2**np.arange(2,10);a.set_xticks(ts,ts);a.xaxis.set_minor_locator(LogLocator(base=2,subs=1+np.arange(1,10)*.1))
 for q,dy in zip(r,[-18,15,15,15,15,-18,16]):
  m=q['method'];x,y,lo,hi=[float(q[u]) for u in ['steps_per_sec','SR_percent','min_speed','max_speed']]
  a.errorbar(x,y,xerr=[[x-lo],[hi-x]],capsize=3,c=sty[m]['color'],fmt='none',lw=1.6)
  a.plot(x,y,**{**sty[m],'markersize':9})
  a.annotate(f'{m}   {y:.1f}%',(x,y),xytext=(16 if m==M[5] else -13 if m==M[2] else 0,dy),textcoords='offset points',va='center',ha='center',color=sty[m]['color'],fontsize=10.5)
 ds=['Inverse P95 latency across 12 tasks and success across 192 trials'];panel(a,0,ds[0],-.209)
 legend(f,[key(m) for m in M],4,10.5)
 finish(f,4,'1x1',ds,['efficiency.csv'],M)
def risk():
 f,(a,b)=pair(11.9,5.15,.38);r=read('threshold')
 grid(a);grid(b);x=vals(r,'tau')
 hs=[]
 for v,l,c,m,s in [(vals(r,'sr')*100,'Success',green,'o','-'),(vals(r,'fs')/48*100,'False stop',red,'D','--'),(vals(r,'timeouts')/48*100,'Timeout',gold,'^','-.')]:
  hs+=a.plot(x,v,color=c,ls=s,marker=m,label=l,lw=2)
 a.axvline(.69,ls=':',color=ink);a.set(ylim=(0,80),ylabel='Trial fraction (%)',xlabel='Stopping threshold');a.set_xticks(x,[f'{p:.2f}' for p in x]);a.tick_params(labelsize=9)
 b.set(xlim=(-1,31),ylim=(26,87),xlabel='False-stop rate (%)',ylabel='SR at 1 m (%)')
 for q in read('metrics'):
  if q['split']!='hard_external':continue
  m=q['method'];x=float(q['fs'])/128*100;y=float(q['sr'])*100;b.plot(x,y,**{**sty[m],'markersize':8})
  off={M[0]:(-10,-10),M[1]:(-10,10)}.get(m,(9,0))
  b.annotate(m,(x,y),xytext=off,textcoords='offset points',ha='left' if off[0]>0 else 'right',va='center',color=sty[m]['color'],fontsize=10)
 ds=['Threshold sweep on 48 validation trials','Fixed policies on 128 test trials']
 for i,u in enumerate([a,b]):panel(u,i,ds[i],-.225)
 legend(f,hs+[key(m) for m in M],5,10.5)
 finish(f,6,'1x2',ds,['threshold.csv','metrics.csv'],M)
def ablate():
 r=read('ablation_ci')[1:];ab={q['method']:q for q in read('ablation') if q['split']=='88'}
 labels=['No topology check','Fixed source height','Gaussian likelihood','Fixed scale','No active planning','RF-A only','Rule-based stop']
 f,(a,b)=pair(12,5.3,.32);f.subplots_adjust(left=.163,wspace=.12)
 for g in [a,b]:g.set_ylim(6.52,-.58);grid(g,'x')
 a.set_yticks(range(7),labels);b.set_yticks([]);a.axvline(0,color=ink,lw=1);a.set_xlim(-52,9);b.set_xlim(0,88)
 for j,q in enumerate(r):
  v,l,u=[-float(q['sr_'+s])*100 for s in ['delta','hi','lo']];c=red if float(q['holm'])<.05 else gray
  a.errorbar(v,j,xerr=[[v-l],[u-v]],fmt='o',color=c,capsize=3,lw=2)
  a.text(-51,j-.24,f'{v:+.1f}',color=c,va='center',fontsize=10)
  at=0
  for fld,c in zip(['wins','timeouts','fs'],[teal,'#bac5cf',orange]):
   n=int(ab[q['method']][fld]);b.barh(j,n,left=at,height=.62,color=c)
   if n>=5:b.text(at+n/2,j,str(n),ha='center',va='center',c=ink if fld=='timeouts' else 'white',fontsize=10)
   at+=n
  assert at==88
 a.set_xlabel('Change in SR (percentage points)');b.set_xlabel('Trials');b.set_xticks([0,20,40,60,80,88])
 ds=['Variant minus WaveSeek, 95% interval','Outcomes on the same 88 trials']
 for j,g in enumerate([a,b]):panel(g,j,ds[j],-.205)
 legend(f,[sym(red,'Holm p < 0.05'),sym(gray,'Holm p >= 0.05')]+[Patch(color=c,label=l)for c,l in zip([teal,'#bac5cf',orange],['Success','Timeout','False stop'])])
 finish(f,7,'1x2',ds,['ablation.csv','ablation_ci.csv'])
def three():
 f,ax=plt.subplots(1,3,figsize=(13.1,4.7));f.subplots_adjust(left=.055,right=.985,bottom=.32,top=.96,wspace=.32)
 for a in ax:grid(a)
 return f,ax
def power():
 f,ax=three();r=read('power')
 ds=[]
 for j,c in enumerate('AB'):
  a=ax[j];v=[q for q in r if q['channel']==c];x=vals(v,'centered_mu');y=vals(v,'centered_y')
  ds.append(f'RF-{c}   r = {np.corrcoef(x,y)[0,1]:.3f}   MAE = {np.mean(abs(x-y)):.2f} dB')
  a.hexbin(x,y,gridsize=37,extent=(-24,17,-24,17),mincnt=1,norm=LogNorm(1,200),cmap=LinearSegmentedColormap.from_list('m',['#d1e5e3',teal,ink]))
  a.plot([-24,17],[-24,17],ls='--',color=orange,lw=1.4)
  a.set(xlim=(-24,17),ylim=(-24,17),xlabel='Predicted change (dB)',ylabel='Observed change (dB)')
  panel(a,j,ds[j],-.245,11.7)
 a=ax[2];ds.append('Error by predicted scale quintile');x=vals(r,'sigma');y=abs(vals(r,'causal_error'))
 idx=np.flatnonzero(np.isfinite(y));groups=np.array_split(idx[x[idx].argsort()],5)
 hs=[sym(orange,'Perfect prediction',None,'--')]
 for v,c,l,m,lt in [(x,blue,'Mean predicted scale','o','-'),(y,red,'Mean absolute error','D','-.')]:
  yy=[v[g].mean() for g in groups];hs+=a.plot(range(1,6),yy,color=c,marker=m,lw=2,ls=lt,label=l)
  for j,w in enumerate(yy):a.text(j+1,w+(1 if c==blue else -1.1),f'{w:.1f}',ha='center',va='center',fontsize=10,c=c)
 a.set(xlim=(.6,5.4),ylim=(0,17),xlabel='Scale quintile (low to high)',ylabel='Magnitude (dB)',xticks=range(1,6));panel(a,2,ds[-1],-.245)
 legend(f,hs);finish(f,8,'1x3',ds,['power.csv'])
def posterior():
 f,ax=three();r=read('snap');z=read('checks')
 ds=['Posterior mode error','Mass within 1 m of source','Top choice agrees in 89.8% of sets']
 for j,(field,end) in enumerate([('err','errend'),('p','massend')]):
  v=np.array([vals([q for q in r if float(q['t'])==sec],field) for sec in (2.25,9,18)]+[vals(z,end)])
  a=ax[j];a.set_xticks(range(4),['First','9 s','18 s','Final']);a.set_xlim(-.4,3.4);a.set_xlabel('Planning instant')
  if not j:
   y=np.median(v,axis=1);lo,hi=np.percentile(v,[25,75],axis=1)
   a.fill_between(range(4),lo,hi,color=blue,alpha=.14);a.plot(range(4),y,'o-',color=blue,lw=2)
   a.set(ylim=(0,8.8),ylabel='Euclidean error (m)')
  else:
   y=v.mean(axis=1)*100;a.bar(range(4),y,width=.59,color=teal);a.set(ylim=(0,80),ylabel='Posterior mass (%)')
  for i,p in enumerate(y):a.annotate(f'{p:.2f}' if not j else f'{p:.1f}%',(i,p),xytext=(0,7),ha='center',textcoords='offset points',color=ink,fontsize=10.5)
  panel(a,j,ds[j],-.25)
 v=read('eig');a=ax[2];x,y=[np.concatenate([np.fromstring(q[k],sep=' ') for q in v]) for k in ['fast','mc']]
 a.scatter(x,y,c=purple,s=8,alpha=.24,edgecolors='none')
 a.plot([0,1.9],[0,1.9],ls='--',c=orange)
 a.set(xlabel='Fast information gain (nat)',ylabel='Monte Carlo estimate (nat)',xlim=(-.05,1.9),ylim=(-.05,1.9));panel(a,2,ds[2],-.25,11.5)
 legend(f,[sym(blue,'Median','o','-'),Patch(color=blue,alpha=.18,label='Interquartile range'),Patch(color=teal,label='Mean'),sym(purple,'Candidate action'),sym(orange,'Equal estimates',None,'--')])
 finish(f,9,'1x3',ds,['snap.csv','checks.csv','eig.csv'])
def stopping():
 f,(a,b)=pair(11.4,4.98,.333);f.subplots_adjust(wspace=.41)
 grid(a,'y');r=[q for q in read('stops') if int(q['eligible'])]
 v=vals(r,'q');d=vals(r,'d');groups=[v[(d>l)&(d<=h)] for l,h in [(0,.5),(.5,.75),(.75,1),(1,2),(2,4),(4,999)]]
 bp=a.boxplot(groups,showfliers=False,whis=(10,90),patch_artist=True,widths=.58,medianprops=dict(color=ink,lw=1.9))
 for i,p in enumerate(bp['boxes']):p.set(facecolor=teal if i<3 else blue,alpha=.45)
 a.set_xticks(range(1,7),[f'{l}\n{len(g):,}' for l,g in zip(['0-.5','.5-.75','.75-1','1-2','2-4','>4'],groups)])
 a.set(ylim=(-.03,1.04),xlabel='Geodesic distance (m) and sample count',ylabel='Stopping score q')
 a.axhline(.69,c=red,ls='--',lw=1.5)
 cnt=np.zeros((3,3),int)
 for r in read('events'):
  i=2 if r['trigger']=='False' else int(float(r['d_first'])>1)
  j=2 if r['stop']=='False' else int(float(r['d_end'])>1);cnt[i,j]+=1
 assert cnt.sum()==192
 b.set(xticks=[.5,1.5,2.5],xticklabels=['Success','False stop','Timeout'],yticks=[.5,1.5,2.5],yticklabels=['Within 1 m','Beyond 1 m','Never'],xlim=(0,3),ylim=(3,0),xlabel='Final outcome',ylabel='First eligible trigger')
 for i,j in np.ndindex(3,3):
  n=cnt[i,j];b.add_patch(Rectangle((j+.015,i+.015),.97,.97,color=[teal,red,blue][j],alpha=.055+.9*np.log1p(n)/np.log(151)))
  b.text(j+.5,i+.5,str(n),ha='center',va='center',fontsize=16,color='white' if n>30 else ink)
 ds=['Score by distance, 10th to 90th percentiles','First trigger and final outcome (trials)']
 for i,u in enumerate([a,b]):panel(u,i,ds[i],-.295)
 legend(f,[Patch(color=teal,alpha=.45,label='Within 1 m'),Patch(color=blue,alpha=.45,label='Beyond 1 m'),sym(red,'Score threshold 0.69',None,'--')])
 finish(f,10,'1x2',ds,['stops.csv','events.csv'])
def ground(a,z):
 w,h=z['dims'];a.set(xlim=(-.35,w+.35),ylim=(-.35,h+.35),aspect='equal');a.axis('off')
 for x,y,w0,h0 in z['boxes']:a.add_patch(Rectangle((x-w0/2,y-h0/2),w0,h0,color='#c4cbd0',lw=0))
 a.add_collection(LineCollection(np.array(z['segments']).reshape(-1,2,2),colors='#657079',linewidths=1.05,zorder=2))
def mosaic():
 r=json.loads((data/'mosaic.json').read_text());f,ax=plt.subplots(3,4,figsize=(13.5,11.2));f.subplots_adjust(left=.01,right=.99,top=.994,bottom=.122,hspace=.24,wspace=.08)
 methods=[M[1],M[2],M[4],W];ds=[]
 for j,(a,v) in enumerate(zip(ax.flat,r)):
  ground(a,v)
  for i,m in enumerate(methods):
   z=v['methods'][m];x,y=np.array(z['xy']).T
   a.plot(x,y,**{**sty[m],'markevery':max(1,len(x)//5),'markersize':3.8,'linewidth':2.1 if i==3 else 1.5,'zorder':3+i*.2})
   a.plot(x[-1],y[-1],marker='o' if z['sr'] else 'X' if z['fs'] else '^',c=sty[m]['color'],mec='white',mew=.7,ms=8,zorder=6+i)
  a.plot(*v['tx'],marker='*',color=red,ms=13,mec='white',mew=.5,zorder=10)
  a.plot(*v['start'],marker='s',color=ink,ms=6,mec='white',zorder=11)
  a.plot([.25,1.25],[-.16,-.16],color=ink,lw=1.3);a.text(1.48,-.17,'1 m',fontsize=7.5,va='center')
  ds.append(v['id']+'    '+('Success' if z['sr'] else 'False stop' if z['fs'] else 'Timeout')+f"    {z['distance']:.2f} m")
  panel(a,j,ds[-1],-.038,11)
 legend(f,[key(m) for m in methods]+[sym(ink,'Start','s'),sym(red,'Source','*',ms=12),sym(ink,'Success'),sym(ink,'False stop','X'),sym(ink,'Timeout','^')],5,11.5)
 finish(f,11,'3x4',ds,['mosaic.json'],methods)
def spatial(a,z,i):
 x=z['tr'];xy=x[:i+1,1:3];p=z['post'][i].T
 a.imshow(p,origin='lower',extent=(0,16,0,16),cmap=LinearSegmentedColormap.from_list('prob',['#ffffff','#f8ddba',orange,'#a8481e']),norm=plt.matplotlib.colors.PowerNorm(.32,vmin=0,vmax=p.max()),interpolation='nearest')
 ground(a,z)
 a.plot(*xy.T,c='white',lw=4,zorder=3);a.plot(*xy.T,c=blue,lw=2,zorder=4)
 for xx,m,c,size in [(xy[0],'s',ink,6),(z['tx'][:2],'*',red,14),(xy[-1],'o',blue,7),(x[i,5:7],'X',purple,8)]:
  a.plot(*xx,marker=m,ms=size,c=c,mec='white',mew=.75,zorder=6)
def tracks(k):
 names=['R043_1','R153_2','B09_3'] if k==12 else ['B21_2','B02_2','R153_3']
 f,ax=plt.subplots(3,4,figsize=(14,10.45),gridspec_kw=dict(width_ratios=[1,1,1,1.65]))
 f.subplots_adjust(left=.02,right=.946,top=.976,bottom=.153,hspace=.43,wspace=.28)
 ds=[]
 for j,n in enumerate(names):
  z=np.load(data/(n+'.npz'));x=z['tr'];t=z['tick'];assert np.allclose(x[:,0],t[:,0])
  for col,i in enumerate([0,len(x)//2,len(x)-1]):
   a=ax[j,col];spatial(a,z,i);ds.append(f'{n}   {x[i,0]:.1f} s   |   {x[i,8]:.2f} m');panel(a,4*j+col,ds[-1],-.045,10.5)
  a=ax[j,3];b=a.twinx();grid(a)
  a.plot(t[:,0],x[:,7],color=blue,lw=1.9,marker='o',ms=4,markevery=12);b.plot(t[:,0],t[:,5],color=teal,ls='--',marker='s',ms=4,markevery=12,lw=1.85)
  b.axhline(.69,c=red,ls=':',lw=1.25);a.set(xlim=(0,t[-1,0]+1),ylim=(0,max(x[:,7])*1.1),ylabel='Distance (m)');b.set_ylim(-.01,1.03);b.set_ylabel('Score q',color=teal)
  a.tick_params(axis='y',colors=blue);b.tick_params(axis='y',colors=teal,labelsize=10)
  ds.append(f"{n}   Time (s)   |   End {float(z['end_distance']):.2f} m");panel(a,4*j+3,ds[-1],-.15,11)
 legend(f,[sym(ink,'Start','s'),sym(red,'Source','*',ms=12),sym(purple,'Mode','X'),sym(blue,'Robot'),Patch(color=orange,label='Posterior'),sym(blue,'Distance','o','-'),sym(teal,'Score','s','--'),sym(red,'Threshold',None,':')],8,11,y=.013)
 finish(f,k,'3x4',ds,[n+'.npz' for n in names])
def method():
 f=plt.figure(figsize=(14,6.8));z=np.load(data/'R153_2.npz')
 def box(x,y,w,h,label,detail,c,fill,fs=13):
  f.add_artist(FancyBboxPatch((x,y),w,h,transform=f.transFigure,boxstyle='round,pad=0.002,rounding_size=.011',fc=fill,ec=c,lw=1))
  f.text(x+w/2,y+h*.685,label,color=c,ha='center',va='center',size=fs)
  f.text(x+w/2,y+h*.3,detail,color=ink,ha='center',va='center',size=10.6)
 def arrow(x,y,u,v,c=ink):
  f.add_artist(FancyArrowPatch((x,y),(u,v),transform=f.transFigure,arrowstyle='-|>',mutation_scale=13,lw=1.2,color=c))
 def rule(x,y,u,v,c=teal):
  f.add_artist(Line2D([x,u],[y,v],transform=f.transFigure,lw=1.3,color=c))
 for i,(l,d,c,bg1) in enumerate([('Dual RF + 2D LiDAR','Power samples and geometry',ink,'#f5f6f7'),('EM world model','Power mean and scale per pose',blue,'#edf4fa'),('Bayesian localization','Offset-invariant Student-t update',orange,'#fcf4ea'),('Motion and stopping','Waypoints, scan angles and stop',teal,'#eaf5f3')]):
  box(.012+i*.25,.849,.225,.12,l,d,c,bg1,14)
  if i:arrow(.24+(i-1)*.25,.909,.258+(i-1)*.25,.909)
 a=f.add_axes([.008,.417,.224,.396]);a.imshow(plt.imread(data/'robot.png'));a.axis('off')
 b=f.add_axes([.288,.49,.176,.298]);r=z['rad'];r=r[r[:,1]==6];grid(b)
 for i,(c,m) in enumerate([(blue,'o'),(orange,'^')]):
  yy=r[:,i+4];b.plot(r[:,3],yy-yy.mean(),color=c,marker=m,lw=1.85,label='RF-'+('AB'[i]))
  yy=r[:,i+6];b.plot(r[:,3],yy-yy.mean(),color=c,marker=m,mfc='white',ms=5,lw=1.5,ls='--')
 b.set(xlabel='Scan angle (deg)',ylabel='Relative power (dB)',xticks=[10,40,70,100,130]);b.tick_params(labelsize=9)
 c=f.add_axes([.519,.421,.202,.397]);spatial(c,z,66)
 d=f.add_axes([.786,.49,.191,.298]);grid(d);t=z['tick']
 d.axhline(.69,c=red,lw=1.4,ls=':');d.plot(t[:,0],t[:,5],color=teal,marker='s',markevery=9,ms=4,lw=2)
 d.scatter(t[-4:,0],t[-4:,5],s=28,ec='white',lw=.5,c=teal,zorder=5)
 d.set(xlabel='Time (s)',ylabel='Stop score',xlim=(0,48),ylim=(-.02,1.03));d.tick_params(labelsize=9)
 d.text(1.7,.735,'Threshold 0.69',color=red,fontsize=10)
 ds=['Directional antenna pair','Keyframe at 19.35 s','Source posterior at %.2f s'%z['tr'][66,0],'Four consecutive checks']
 for i,ds0 in enumerate(ds):f.text(.124+.25*i,.38,f'({pf.panel_code(i)}) '+ds0,ha='center',va='center',fontsize=12)
 box(.018,.145,.274,.145,'Execute and sense again','A* route, safety filter and antenna sweep',blue,'#edf4fa')
 box(.337,.145,.283,.145,'Select an action','Information gain, progress and exploration',ink,'#f5f6f7')
 box(.665,.145,.216,.145,'Verify proximity','5 pose / posterior + 2 RF features',teal,'#eaf5f3',12.5)
 arrow(.777,.348,.777,.294,teal)
 arrow(.665,.216,.624,.216,teal);arrow(.334,.216,.295,.216,teal)
 f.text(.641,.235,'Move',ha='center',fontsize=9,color=teal)
 f.text(.907,.235,'Pass',ha='center',fontsize=9,color=teal)
 arrow(.884,.216,.932,.216,teal)
 f.text(.962,.216,'Stop',ha='center',va='center',fontsize=13,color='white',bbox=dict(boxstyle='round,pad=.48',fc=teal,ec=teal))
 arrow(.125,.294,.125,.348,teal)
 legend(f,[sym(blue,'RF-A','o','-'),sym(orange,'RF-B','^','-'),sym(ink,'Prediction',None,'--'),sym(red,'True source','*',ms=12),sym(purple,'Mode','X'),sym(blue,'Robot path',None,'-'),sym(teal,'Stop score','s','-')],7,11,.012)
 finish(f,1,'1x4',ds,['R153_2.npz','robot.png'],kind='closed loop')
if __name__=='__main__':
 run={1:method,2:lambda:line(2),3:latency,4:efficiency,5:lambda:line(5),6:risk,7:ablate,8:power,9:posterior,10:stopping,11:mosaic,12:lambda:tracks(12),13:lambda:tracks(13)}
 for k in list(map(int,sys.argv[1:])) or list(run):run[k]()
