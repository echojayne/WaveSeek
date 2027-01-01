import csv,hashlib,io,json,zipfile,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(f):
 with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
rec=here/'records' if (here/'records').is_dir() else here.parent.parent/'outputs'
native=rec/'simple-experiments.zip'; full=rec/'rf-lidar.zip' if (rec/'rf-lidar.zip').exists() else rec/'WaveSeek_RF复算与轨迹.zip'
assert sha(native)=='1a20727b5d396a6c89382430310f23b770436463e4ad1097dfb6195113fa638a'
assert sha(full)=='5280462b7c255af798be37cabc16dbd0b22e94db6c11d0c77cfa505ccbed66c7'
assert sha(here/'snapshot.zip')=='74447ccd6f79b9cde63859229b77e5172d7b175cdc38f1bc716ea825071825e6'
app=zipfile.ZipFile(here/'snapshot.zip')
z=zipfile.ZipFile(native); f=zipfile.ZipFile(full)
for c in [app,z,f]:assert c.testzip() is None
for p in ['simple.json','run_simple.py','compact.py','collect.py']:
 assert z.read(p)==app.read('snapshot/data/simple_range_1229/'+p)==f.read('simple_range_1229/'+p)
assert json.loads(z.read('simple.json'))['A2_075']==json.loads(app.read('snapshot/frozen.json'))['stop']
for p in ['online_ep.csv','extra96_ep.csv']:assert z.read(p)==f.read('rflidar_1229/inputs/'+p)
def read(p):return list(csv.DictReader(io.StringIO(f.read('rflidar_1229/results/'+p).decode())))
rows=read('episodes.csv')
for item in read('scores.csv'):
 group,arm,suite,r=item['group'],item['method'],item['scene'],float(item['r'])
 subset=[x for x in rows if x['group']==group and x['method']==arm and (suite=='all' or x['suite']==suite)]
 assert len(subset)==len(set(x['id'] for x in subset))==int(item['n'])
 good=lambda x:float(x['dist'])<=r and x['collision']=='0'
 win=lambda x:bool(good(x) and x['stop']=='1')
 assert sum(map(win,subset))==int(item['success'])
 assert sum(x['stop']=='1' and float(x['dist'])>r for x in subset)==int(item['errors'])
 for name,calc,scale in [('sr',win,100),('reach',good,100),('spl',lambda x:win(x)*float(x['spl']),1),('soft',lambda x:float(x['soft']),1)]:
  avg=statistics.mean(statistics.mean(calc(x) for x in subset if x['suite']==s) for s in {x['suite'] for x in subset})
  assert abs(scale*avg-float(item[name]))<=scale*.00000501,(arm,name,avg)
for m in ['B3_Omni','TrackerBots','Ly_RSS','PIRL_WIN','RadioUNet_C','IPP_Net','TransPathNet','A2_075']:
 assert {(r['suite'],r['id']) for r in rows if r['group']=='archive' and r['method']==m}=={(r['suite'],r['id']) for r in rows if r['group']=='own' and r['method']=='V3_Omni'}
print('Verified models, inputs and archives. Checked',len(rows),'episode rows and',len(read('scores.csv')),'metric rows.')
