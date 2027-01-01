import draw
from draw import *
from zstats import t,e,c,col
draw.out=Path("height_art")
draw.out.mkdir(exist_ok=True)
y=col("mode_cond_m")*100
f,(a,b)=pair(w=11.5,height=4.96,b=.339)
ds=['Final posterior mean vs. true height','Absolute error across all 192 trials']
a.set(xlim=(35,97),ylim=(35,97),xticks=range(40,100,10),yticks=range(40,100,10),xlabel='True height (cm)',ylabel='Estimated height (cm)')
a.plot([35,97],[35,97],':',c=ink,lw=1.6)
a.axhline(66.5,color=blue,lw=1.7,ls='--')
a.scatter(t,e,s=26,c=teal,alpha=.84,edgecolor='white',lw=.45,zorder=4)
b.set(xlim=(0,40),ylim=(0,102),xticks=range(0,41,5),yticks=range(0,101,20),xlabel='Absolute height error (cm)',ylabel='Trials within tolerance (%)')
lines=[]
for est,clr,ms,l,lab in [(c,blue,'s','--','Fixed at 66.5 cm'),(e,teal,'o','-','Posterior mean'),(y,orange,'^','-.','Conditional mean at XY peak')]:
 x,counts=np.unique(np.round(abs(est-t),10),return_counts=True)
 u=100*np.cumsum(counts)/len(est)
 ln,=b.step(np.r_[0,x,40],np.r_[0,u,100],where='post',c=clr,ls=l,lw=1.95,marker=ms,ms=5.6,markevery=(7,19),mec='white',mew=.5,label=lab)
 lines.append(ln)
for i,ax in enumerate([a,b]):
 grid(ax);panel(ax,i,ds[i],-.223,12)
legend(f,[lines[1],lines[0],lines[2],sym(ink,'Perfect estimate',None,':')],n=4,sz=10.7,y=.015)
finish(f,11,'1x2',ds,['height.csv'])

