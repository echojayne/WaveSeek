from graphics import *
r=read('episodes')
rr=[]
show=['old','PIRL-WIN','Ly-RSS',A]
cols['old']='#795498';styles['old']=':'
f,ax=plt.subplots(1,2,figsize=(12.8,5.45))
f.subplots_adjust(left=.068,right=.978,bottom=.238,top=.702,wspace=.19)
title(f,'把成功半径从 1 m 收紧，结果会怎样？','相同的 192 场轨迹只改变评分半径。实线与虚线表示不同方法，竖线标出 0.5、0.75、1 m。误停率分母为全部任务。')
for a,lab in zip(ax,['A    成功率（三组等权）','B    误停率（所有任务）']):
    clean(a,lab,'评分半径（m）');fmt(a,95)
    a.set_xticks([.1,.25,.5,.75,1,1.25,1.5]);a.set_xlim(.1,1.5)
    for u in [.5,.75,1]:a.axvline(u,c='#aabdc9',lw=1,ls='--')
for name in names+['old']:
    rows=[v for v in r if v['method']==name]
    xs=np.arange(10,151)/100
    yy=[];ff=[]
    for x in xs:
        ok=lambda v:int(v['stopped']) and not int(v['collision']) and float(v['d'])<=x
        sr=np.mean([np.mean([ok(v) for v in rows if v['suite']==s]) for s in suites]);fs=np.mean([int(v['stopped']) and float(v['d'])>x for v in rows])
        yy.append(sr*100);ff.append(fs*100)
        rr.append(dict(method=name,radius=x,sr=sr,fs=fs))
    if name in show:
        for a,y in zip(ax,[yy,ff]):
            a.step(xs,y,where='post',color=cols[name],ls=styles[name],lw=2.8 if name==A else 1.8,label='V3-Omni' if name=='old' else name,zorder=5 if name==A else 3)
        if name==A:
            for a,y in zip(ax,[yy,ff]):
                for j in (40,90):
                    a.scatter(xs[j],y[j],c=teal,s=44,ec='white',zorder=6)
                    a.annotate(f'{y[j]:.1f}%',(xs[j],y[j]),xytext=(0,10 if a==ax[0] else 10),textcoords='offset points',ha='center',color=ink,weight='bold',bbox=dict(fc='white',ec='none',alpha=.83,pad=.4),zorder=7)
f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.005),columnspacing=3.7,handlelength=3.1)
save('radii',rr);savefig(f,'radii')

