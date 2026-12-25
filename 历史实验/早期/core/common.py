"""Shared scalar scoring and deterministic single-request CPU timings."""
import os,sys,csv,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy import linalg as la
from time import perf_counter as now
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
norm=np.linalg.norm
def rel(y,t):
    d=norm(t)
    return float(norm(y-t)/(d if d else 1.))
def mse(y,t): return float(np.mean((y-t)**2))
def gm(g,a,t):
    eye=np.eye(len(a))
    return dict(eG=rel(g,t),rAG=rel(a@g,eye),rGA=rel(g@a,eye),MAE=np.abs(g-t).mean(),MSE=mse(g,t))
def xm(x,ax,b,t):
    return dict(eX=rel(x,t),rX=rel(ax,b))
def bench(fn,reps=5,warm=1):
    for _ in range(warm): fn()
    times=[]
    for _ in range(reps):
        t=now()
        y=fn()
        times.append(now()-t)
    return y,float(np.median(times))
def dump(path,rows):
    if not rows: return
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def metrics(method,tag,rows):
    dump(ROOT/method/(tag+'.csv'),rows)
    print(method,tag,len(rows),flush=True)
def store(method,tag,**kw):
    f=ROOT/method/(tag+'.npz')
    np.savez_compressed(f,**kw)
    with np.load(f) as w: return {k:w[k] for k in w}
def record(method,task,family,n,split,sample_id,**kw):
    return dict(method=method,task=task,family=family,n=n,split=split,sample_id=sample_id,**kw)
def seed(*args): return np.random.default_rng([20261224,*args])
