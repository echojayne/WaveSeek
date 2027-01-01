"""Offline integrity and result checks. Default mode is read only."""
import csv,os,json,sys,math,statistics as st,collections
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]; os.chdir(root)
rel=next(Path('releases').glob('WaveSeek*/snapshot'))
cfg=json.loads((rel/'frozen.json').read_text())
for p in rel.rglob('*'):
    if p.is_file() and len(p.relative_to(rel).parts)>1:
        f=p.relative_to(rel)
        assert p.read_bytes()==f.read_bytes(),str(f)
S=Path('data/simple_range_1229'); arm=cfg['arm']
assert json.loads((S/'simple.json').read_text())[arm]==cfg['stop']
src=Path('data/a2_paper_1230/full');out=Path('reports/main')
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,a):
    if '--build' in sys.argv:
        with (out/n).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
    assert read(out/n)==[{k:str(v) for k,v in t.items()} for t in a]
names=['TrackerBots','Ly-RSS','PIRL-WIN','RadioUNet-C','IPP-Net','TransPathNet','WaveSeek']
splits=['proc_std64','proc_hard48','icassp_30']
a=[t for t in read(src/'episodes.csv') if t['method'] in names]
assert len(a)==1344
w=[t for t in a if t['method']=='WaveSeek']
ids={t['id'] for t in w}
assert len(ids)==192 and [sum(t['suite']==s for t in w) for s in splits]==[64,48,80]
for t in w:
    with np.load(S/arm/(t['id']+'.npz')) as q:m=json.loads(str(q['meta']))
    assert t['suite']==m['suite'] and int(t['sr'])==int(m['sr_stop']) and int(t['fs'])==int(m['false_stop']) and abs(float(t['d'])-m['geo_exact'])<1e-7
for folder in ['a2_validation_1229','waveseek_z_eval_1230']:
    assert ids=={p.stem for p in Path('data',folder,'traces').glob('*.npz')}
height=read(Path('data/waveseek_z_eval_1230/height.csv'))
assert ids=={t['task'] for t in height} and len(height)==192
metrics=read(src/'metrics.csv')
for n in names:
    b=[t for t in a if t['method']==n];assert len(b)==len(ids) and {t['id'] for t in b}==ids
    agg=next(t for t in metrics if t['method']==n and t['split']=='macro')
    for m in ['sr','sr05','reach','spl','soft']:
        x=st.mean(st.mean(float(t[m]) for t in b if t['suite']==s) for s in splits)
        assert abs(x-float(agg[m]))<1e-6,(n,m,x,agg[m])
assert [sum(int(t[m]) for t in w) for m in ['sr','fs']]==[157,4]
assert sum(1-int(t['stopped']) for t in w)==31
save('episodes.csv',a)
save('main.csv',[t for t in metrics if t['method'] in names and t['split']=='macro'])
save('scenes.csv',[t for t in metrics if t['method'] in names and t['split'] in splits])
save('test192.csv',[dict(id=t['id'],suite=t['suite'],archive=str(S/arm/(t['id']+'.npz'))) for t in w])
assert len(list(Path('data/real_robot_logs_20261223/logs').glob('*.jsonl')))==51
assert len(list(Path('261223实机实验结果').glob('*.mp4')))==10
assert len(list(Path('reports/figures').glob('*.png')))==14
print('OK | 192 test tasks, 1344 paired rows, 157 successes / 4 false stops / 31 timeouts, two 192-trace diagnostics, 51 field logs, 10 videos')
