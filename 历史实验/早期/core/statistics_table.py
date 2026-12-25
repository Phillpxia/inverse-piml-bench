"""Aggregate per-sample results. Repeated seeds never increase the independent count."""
from common import *
from collections import defaultdict
import math
def records(path):
    with open(path,encoding='utf-8-sig') as f: yield from csv.DictReader(f)
def score(row):
    keys=['eG','rAG','rGA','eX','rX','eH','rH','eE','eK','ePhi']
    return max(float(row[k]) for k in keys if row.get(k))
def wilson(p,n):
    z=1.95996398454
    d=1+z*z/n
    a=(p+z*z/(2*n))/d
    b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,a-b),min(1.,a+b)
def group():
    by=defaultdict(list)
    fields='series method task family n train_n split kind kappa_level eta r'.split()
    total=0
    for path in sorted(ROOT.glob('*/*.csv')):
        for row in records(path):
            if not row.get('task') or not row.get('method'):break
            row['series']='controls' if path.stem.startswith('audit') else 'benchmark'
            if row['family'] in ('D1','D2','D3'):row['kappa_level']=row['kappa']
            by[tuple(row.get(x,'') for x in fields)].append(row)
            total+=1
    output=[]
    for k,rows in sorted(by.items()):
        r=dict(zip(fields,k))
        arr=defaultdict(list)
        for v in rows:arr[v['sample_id']].append(v)
        err=np.array([np.median([score(v) for v in vs]) for vs in arr.values()])
        worst=np.array([max(score(v) for v in vs) for vs in arr.values()])
        assert np.isfinite(err).all()
        n=len(err)
        r.update(n_cases=n,n_rows=len(rows),median=round(float(np.median(err)),20),
                 p95=np.quantile(err,.95),maximum=worst.max())
        for t in [.01,.001,.0001,.000001]:
            rate=(worst<=t).mean()
            r[f'pass_{t:g}']=rate
            if t==.01: r['lower95'],r['upper95']=wilson(rate,n)
        for col in ['t_total_s','t_build_s','t_apply_s','t_offline_s','eG','rAG','rGA','eX','rX','eH','rH','eE','eK','ePhi']:
            med=[float(v[col]) for v in rows if v.get(col)]
            if med:r[col+'_median']=np.median(med)
        output.append(r)
    dump(ROOT/'分组统计.csv',output)
    print('groups',len(output),'records',total)
def paired():
    out=[]
    for n in (64,128,256,100000):
        by=defaultdict(dict)
        for row in records(ROOT/'G4_POD_Kernel'/f'audit_{n}.csv'):
            by[row['split'],row['kind']][row['sample_id']]=row
        for (split,kind),data in sorted(by.items()):
            if kind in ('Woodbury','LU'):continue
            for ref in (['LU','trig','spline'] if n==100000 else ['Woodbury','LU','spline']):
                if ref==kind:continue
                baseline=by[split,ref]
                names=list(data)
                assert all(baseline[i]['p']==data[i]['p'] for i in names)
                def values(d):return np.array([float(d[i]['t_total_s']) for i in names])
                x,y=values(data),values(baseline)
                def rate(d,t):return np.mean([score(d[i])<=t for i in names])
                speed=np.median(y/x)
                rng=seed(n,70)
                lo,hi=np.quantile(np.median(rng.choice(y/x,(4000,len(x))),axis=1),[.025,.975])
                diff=np.median(y-x)
                off=float(data[names[0]]['t_offline_s'])-float(baseline[names[0]]['t_offline_s'])
                for t in [.01,.001,.0001,1e-6]:
                    ok=min(rate(data,t),rate(baseline,t))>=.95
                    out.append(dict(n=n,split=split,model=kind,baseline=ref,tolerance=t,count=len(x),pass_model=rate(data,t),
                                    pass_base=rate(baseline,t),online_s=np.median(x),baseline_s=np.median(y),extra_offline_s=off,
                                    paired_ratio=speed if ok else None,CI_lo=lo if ok else None,CI_hi=hi if ok else None,
                                    N_star=math.ceil(max(off,0)/diff) if ok and diff>0 else None,
                                    verdict='精度未通过' if not ok else '未见稳定优势' if lo<=1 else '快于对照'))
    dump(ROOT/'配对计时.csv',out)
def reuse():
    out=[]
    for folder in ['G8_Rod','G9_Fourier','G10a_Probing','G10b_Green','core']:
        groups=defaultdict(list)
        name='results' if folder.startswith(('G8','G9')) else 'fixed'
        for row in records(ROOT/folder/(name+'.csv')):
            groups[row['n'],row['kind'],row['split'],row['r']].append(row)
        for (n,kind,split,r),rows in groups.items():
            for q in (1,4,16,64,256):
                tm=[float(v['t_build_s'])+q*float(v['t_apply_s']) for v in rows]
                out.append(dict(folder=folder,kind=kind,n=n,split=split,r=r,reuse=q,requests=len(rows),
                        total_s_median=np.median(tm),pass_1pct=np.mean([score(v)<=.01 for v in rows])))
    dump(ROOT/'复用测算.csv',out)
if __name__=='__main__':group();paired();reuse()
