from pathlib import Path
import json,csv,zipfile,hashlib
D=Path(__file__).resolve().parent
def read(name):
    with open(D/(name+'.csv')) as h:return list(csv.DictReader(h))
def results():
    out={k:read(k) for k in ['ref','online','by_scenario','ci','verified','val_mu','comparison','extra96','paired']}
    out['params']=json.loads((D/'simple.json').read_text())
    out['arms']={}
    for name in ['ref_ep','online_ep']:
        for r in read(name):
            if name=='ref_ep' and (r['arm']!='dual' or r['split']!='test'): continue
            out['arms'].setdefault(r['arm'],[]).append([r['id'],r['suite'],round(float(r['dist']),7),int(r['stop']),int(r['col']),round(float(r['t']),3)])
    for a,rows in out['arms'].items():
        assert len(rows)==192 and len(set(r[0] for r in rows))==192
        assert set(r[0] for r in rows)==set(r[0] for r in out['arms']['dual'])
    assert len(out['arms'])==8
    (D/'summary.json').write_text(json.dumps(out,separators=(',',':')))
    (D/'scope.json').write_text(json.dumps({a:len(rows) for a,rows in out['arms'].items()}))
    return out
if __name__=='__main__':
    for line in (D/'fit.sha256').read_text().splitlines():
        h,path=line.split();assert hashlib.sha256((D/path).read_bytes()).hexdigest()==h
    data=results()
    with zipfile.ZipFile(D/'simple-experiments.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for pat in ['*.py','*.csv','*.md','*.sha256','*.json','*.log','sample/*.npz']+[a+'/*.npz' for a in data['arms'] if a!='dual']:
            for p in sorted(D.glob(pat)):
                if '.tmp' not in p.name and p.name not in ['rollup.log']: z.write(p,str(p.relative_to(D)))
    with zipfile.ZipFile(D/'simple-experiments.zip') as z:
        assert z.testzip() is None
        print(len(z.namelist()),hashlib.sha256((D/'simple-experiments.zip').read_bytes()).hexdigest())
