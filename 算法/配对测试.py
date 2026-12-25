"""每个方法、阶数和类别 100 个未参与训练或选模的算例。"""
import gc,os,sys,csv,time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
import torch as t
from 算例 import Mesh,geom,F,S,P
from 超采样 import Extended
from 传统直接法.求解 import direct
from 全连接神经网络.网络 import load
from pathlib import Path
LABELS=['传统直接法','全连接神经网络']
COLS=['类别','阶数','序号','输出行数','输出列数','平均时间毫秒','相对误差','左残差','右残差','方程相对残差','角点单位阵相对差','相对误差不超过百分之一','整逆准入','单例计时次数']
def rel(x,y):return np.linalg.norm(x-y)/np.linalg.norm(y)
def dense(k,n,i):
    gen=t.Generator(device='cuda').manual_seed(73571244+100000000*k+1000*n+i)
    def orth():
        q,r=t.linalg.qr(t.randn((n,n),generator=gen,device='cuda',dtype=t.float64))
        return q*r.diag().sign()
    u=orth();v=u if k else orth()
    s=t.logspace(0.,-2.,n,dtype=t.float64,device='cuda')
    return ((u*s)@v.T).cpu().numpy(),((v/s)@u.T).cpu().numpy()
def blocks(mesh,i):
    rng=np.random.default_rng([721944,mesh.n,i,2])
    e=rng.uniform(1,10,mesh.m**2)
    a,b=mesh.assemble(e)
    a=a.tocsr();a.sort_indices()
    assert np.array_equal(np.repeat(np.arange(mesh.n),np.diff(a.indptr))*mesh.n+a.indices,mesh.ia)
    return a,np.ascontiguousarray(b),e
def reference(k,a,b,patch):
    if k==4:
        # Independent: different ordering and pivoting, eight vector solves,
        # explicit corner inverse; check the interpolation and rigid motions.
        M=patch.M;m=patch.m
        L=patch.L
        factor=splu(a.tocsc(),permc_spec='COLAMD')
        rhs=-(b@L)
        w=np.column_stack([factor.solve(r) for r in rhs.T])
        assert rel(a@w,rhs)<1e-11
        rows=(np.arange(2*(M-1)**2).reshape(M-1,M-1,2)[patch.pad-1:patch.pad+m,patch.pad-1:patch.pad+m]).ravel()
        assert np.array_equal(rows,patch.idx)
        v=w[rows]
        c=v[patch.corners]
        cn=np.linalg.cond(c)
        assert cn<1.e7
        gt=v@np.linalg.inv(c)
        xy=np.indices((m+1,m+1))[::-1].reshape(2,-1).T/m
        R=np.column_stack([np.tile(np.eye(2),(len(xy),1)),np.stack([-xy[:,1],xy[:,0]],axis=1).ravel()])
        rigid=rel(gt@R[patch.corners],R)
        corner=rel(gt[patch.corners],np.eye(8))
        assert max(rigid,corner)<1.e-10
        return gt,[cn,rigid,corner]
    # Full precision reference on a separate device with a different solver.
    A=t.tensor(a.toarray(),dtype=t.float64,device='cuda')
    L=t.linalg.cholesky(A)
    G=t.cholesky_inverse(L)
    if k==3:G=G@t.as_tensor(b,device='cuda')
    return G.cpu().numpy(),[]
def linear(z,W,b):
    # Second implementation, double precision without allocating a full cast of large weights.
    width=max(1,4_194_304//W.shape[1])
    return np.concatenate([a.astype('float64')@z for a in np.array_split(W,(len(W)+width-1)//width)])+b
def verify(net,z,y):
    state={k:v.numpy() for k,v in net['state'].items()}
    u=(z.ravel()-net['mx'].numpy())/net['sx']
    v=linear(u,state['fc1.weight'],state['fc1.bias'])
    pred=linear(np.maximum(v,0),state['fc3.weight'],state['fc3.bias'])
    ref=pred*net['sy']+net['my'].numpy()
    diff=rel(y.ravel(),ref)
    assert diff<2e-10,diff
    return diff
def score(k,y,gt,a,b,patch):
    e=rel(y,gt);f=[None]*4;ok=None
    if k<3:
        I=np.eye(len(y))
        f[0]=rel(a@y,I);f[1]=rel(y@a,I)
        ok=int(max(e,*f[:2])<=.01)
    elif k==3:f[2]=rel(a@y,b)
    else:f[3]=rel(y[patch.corners],np.eye(8))
    assert np.isfinite(e) and all(np.isfinite(x) for x in f if x is not None)
    return [e,*f,int(e<=.01),ok]
def measured(f,reps):
    result=[]
    for _ in range(reps):
        start=time.perf_counter_ns()
        y=f()
        result.append((time.perf_counter_ns()-start)*1.e-6)
    return y,float(np.mean(result))
@t.inference_mode()
def one(k,n,folder,count):
    meta,pred=load(k,n,'cpu')
    patch=Extended(n) if k==4 else None
    mesh=Mesh(n) if k>=2 else None
    reps=[5,3,2,1][S.index(n)]
    rows=[[],[]];aux=[];start=time.perf_counter()
    for i in range(count):
        if k<2:
            a,gt=dense(k,n,i);b=None
            def inp():return a.ravel()
        elif k in (2,3):
            a,b,e=blocks(mesh,i)
            gt,_=reference(k,a,b,None)
            def inp():return a.data if k==2 else np.concatenate((a.data,b.ravel()[mesh.ib]))
        else:
            e=patch.materials(i,True)
            l=patch.pad
            assert np.array_equal(e.reshape(patch.M,patch.M)[l:-l,l:-l].ravel(),np.random.default_rng([721944,n,i,2]).uniform(1,10,mesh.m**2))
            a,b=patch.system(e)
            gt,qa=reference(k,a,b,patch)
            aux.append([n,i+1,*qa])
            def inp():return e
        def neural():
            x=t.from_numpy(inp())
            return pred(x).view(*gt.shape).numpy()
        methods=[lambda:direct(k,a,b,patch),neural]
        if i==0:
            for fn in methods:
                for _ in range(4):fn()
            delta=verify(meta,inp(),neural())
        pair=[None,None]
        for j in ([0,1] if i%2==0 else [1,0]):pair[j]=measured(methods[j],reps)
        for j,(y,ms) in enumerate(pair):
            value=score(k,y,gt,a,b,patch)
            if j==0:assert value[0]<1.e-9 and (k>=3 or value[-1]==1) and (k!=3 or value[3]<1.e-10)
            rows[j].append([F[k],n,i+1,*gt.shape,ms,*value,reps])
        del y,gt,pair,a,b
    with (folder/f'{n}_{k}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['方法名称',*COLS])
        for j,items in enumerate(rows):
            for row in items:wr.writerow([LABELS[j],*row])
    if aux:
        with (folder/f'{n}_角点.csv').open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows(aux)
    with (folder/f'{n}_{k}_核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerow([F[k],n,*meta['dims'],meta['train'],meta['val'],len(meta['curve']),meta['best'],meta['before'],meta['curve'][meta['best']-1][-1],delta])
    print('tested',n,F[k],round(time.perf_counter()-start,2),'means',np.array(rows[0],object)[:,5:7].mean(0),np.array(rows[1],object)[:,5:7].mean(0),flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True)
    count=100 if len(sys.argv)<3 else int(sys.argv[2])
    t.set_num_threads(6)
    with threadpool_limits(limits=6):
        for n in (S if len(sys.argv)<4 else [int(v) for v in sys.argv[3:]]):
            for k in range(5):
                if (dest/f'{n}_{k}_核验.csv').exists():continue
                one(k,n,dest,count);gc.collect();t.cuda.empty_cache()
