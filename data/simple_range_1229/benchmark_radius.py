from radius import *
def sources():
    f=D/'comparison_ep.csv'
    if f.exists():
        a=read_csv(f)
        for r in a:
            for k in ['stop','dist','col','min_d','spl','soft','t']:r[k]=float(r[k])
        return a
    out=[]
    for s in ['proc_std64','proc_hard48','icassp_30']:
        for m in map(json.loads,open(D.parent/'ieee_cl_results_eqgain'/(s+'.jsonl'))):
            if m['method']=='V3_Omni':continue
            out.append(dict(arm=m['method'],id=m['cluster_id']+'_'+str(m['ep_idx']),suite=s,stop=int(m['stopped']),dist=m['geo_final_dist_m'],col=int(m['collisions']>0),min_d=m['min_geo_dist_m'],spl=m['spl'],soft=m['soft_spl'],t=m['sim_t_s']))
    write('comparison_ep.csv',out)
    return out
if __name__=='__main__':
    a=sources();out=[]
    for name in sorted(set(r['arm'] for r in a)):
        rows=[r for r in a if r['arm']==name]
        assert len(rows)==192
        base=stats(rows,'test',name)
        for s in base:
            s['boundary_rounding']=sum(r['stop'] and r['dist']==s['r'] for r in rows)
        out.extend(base)
    write('comparison.csv',out)
