from scan import *
import csv,random,itertools,html
out=Path(__file__).resolve().parents[2]/'runs/field';out.mkdir(exist_ok=True,parents=True)
hist=[]; tracks={}
for k,d in D.items():
 a=d[-1] if d else None
 note='时钟回退' if k.startswith('2021') else ''
 if k in err:note='尾行损坏，保留前64行'
 if k[-6:] in ('183734','183930'):note+='；现场档案标注约早停2米'
 if k.endswith('172811'):note+='；放宽时长'
 if k.endswith('173342'):note+='；放宽时长'
 if not d:
  hist.append([k,g(k),0]+['']*10+[note]);continue
 l=[p['plan_ms'] for p in d]
 hist.append([k,g(k),len(d),a['state'],a['t'],a['wheel_m'],round(q(l),2),round(q(l,.95),2),sum(v>450 for v in l),max(u['c_a'] for u in d),max(u['c_b'] for u in d),a['q_t'],a['p_hit'],note])
 if a['wheel_m']>0:
  tracks[k]=[[u[t] for t in ['t','x','y','c_a','c_b','q_t','p_hit','plan_ms']] for u in d]
hcols=['记录编号','组别','规划帧','末时刻 s','轮程 m']
head=['记录编号','分组','有效帧','末状态','末帧 s','轮程 m','P50 ms','P95 ms','超450 ms帧数','A峰 dB','B峰 dB','末帧 q','末帧 p_hit','备注']
assert len(hist)==51 and len(tracks)==32 and sum(map(len,tracks.values()))==5584 and sum(t[3]=='STOP' for t in hist)==7
with (out/'WaveSeek_实机日志复核.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(head);w.writerows(hist)
# Rectangles use lower-left x,y and width,height in metres.
flat=[[1,3,9,3],[1,2.3,9,3.7],[1,3.7,9,2.3]]
scenes=[
 ['直视基准','相同起终点，检查无障碍时的停车精度。',[],flat],
 ['立柱遮挡','中间放置一根 0.8 m 见方的立柱，与 A 成对比较。',[[4.6,2.6,.8,.8]],flat],
 ['单转角','用 L 形现有走廊，或用两面隔板封出灰区。检查隔墙误停。',[[2.5,0,7.5,4]],[[1,1,9,5],[1.5,1,8,4.8],[.9,1.7,8.6,5.2]]],
 ['错位双转角','上、下各留 2 m 开口，检查能否离开局部强反射点。',[[3,0,.2,4],[6.8,2,.2,4]],[[1,1,9,5],[1,2,9,4],[1.3,1.5,8.7,4.5]]],
 ['密集桌椅','固定四组桌柜轮廓，让中间通道与两侧绕行都可走。记录原地振荡。',[[2,.9,1.5,2.7],[4.7,2.4,1.5,2.7],[7.4,.9,.8,2.7],[2.1,4.8,1.4,.8]],[[1,2,9,4],[1,3.2,9,2],[1,4,9,3]]]]
names=['WaveSeek','Ly-RSS','PIRL-WIN']
rand=random.Random(1223); plan=[]
for i,s in enumerate(scenes):
 orders=list(itertools.permutations(names));rand.shuffle(orders)
 jobs=list(itertools.product(range(3),[0,180]));rand.shuffle(jobs)
 for (pi,deg),order in zip(jobs,orders):
  k='ABCDE'[i]+str(pi+1)+('F' if deg==0 else 'R')
  for n,m in enumerate(order):plan.append([k+'-'+str(n+1),k,s[0],m,*s[3][pi],deg])
assert len(plan)==90
with (out/'WaveSeek_实机配对排程.csv').open('w',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['试次','配对号','场景','方法','起X','起Y','源X','源Y','朝向°','运行版本','结局','末时刻s','终点可通行距离m','碰撞0或1','起点最短路m','外部轨迹长m','证据编号及备注']);w.writerows([r+['']*8 for r in plan])
def diagram(i,s):
 name,desc,obs,pairs=s;ch='ABCDE'[i]
 rect=''.join(f'<rect x="{x*40}" y="{(6-y-h)*40}" width="{w*40}" height="{h*40}" fill="#8797a0" stroke="#53636d"/>' for x,y,w,h in obs)
 dots=''
 for j,(x,y,u,v) in enumerate(pairs):
  for a,b,c,sg in [(x,y,'#007f75',-1),(u,v,'#cb572b',1)]:
   dots+=f'<circle cx="{a*40}" cy="{(6-b)*40}" r="5" fill="{c}" stroke="white"/><text font-size="12" font-weight="700" x="{a*40+sg*13}" y="{(6-b)*40+4}" text-anchor="middle" fill="{c}">{j+1}</text>'
 coords=''.join(f'<div><b>{ch}{j+1}</b>　({x}, {y})　→　({u}, {v})</div>' for j,(x,y,u,v) in enumerate(pairs))
 return f'<article><h3>{ch}　{name}</h3><svg viewBox="-16 -9 430 269"><defs><pattern id="pat{i}" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M0 40V0H40" fill="none" stroke="#d2dddf" stroke-width="1.5"/></pattern></defs><rect width="400" height="240" fill="url(#pat{i})" stroke="#506976"/>{rect}{dots}<g fill="#516571" font-size="12"><text y="254">0</text><text x="375" y="254">10 m</text><text x="-14" y="9">6</text></g></svg><p>{desc}</p><div class="coords">{coords}</div><small>障碍 (x, y, 宽, 深)　{ "　".join(map(str,obs)) or "无"}</small></article>'
html0=Path(__file__).with_name('panel.html').read_text()
for k,o in [('HIST',hist),('COLS',head),('TRACES',tracks),('PLAN',plan),('NAMES',names)]:
 html0=html0.replace('@@'+k+'@@',json.dumps(o,ensure_ascii=False,separators=(',',':')))
html0=html0.replace('@@MAPS@@',''.join(diagram(i,s) for i,s in enumerate(scenes)))
(out/'WaveSeek_实机测试与评分.html').write_text(html0)

