"""复用首次逐项实验的数学口径。参考计算不包含在计时内。"""
from 算例 import Mesh,geom,F,S,t
from 超采样 import Extended
from scipy.sparse.linalg import splu
import scipy.sparse as sp
from scipy.linalg import solve
import numpy as np,time
COLS=['类别','阶数','序号','输出行数','输出列数','平均时间毫秒','相对误差','左残差','右残差','方程相对残差','角点单位阵相对差','相对误差不超过百分之一','整逆准入','单例计时次数']

def rel(x,y):return np.linalg.norm(x-y)/np.linalg.norm(y)
def backend():return 'cuda' if t is not None and t.cuda.is_available() else 'cpu'
def dense(k,n,i):
    if backend()=='cpu':
        r=np.random.default_rng(73571244+100000000*k+1000*n+i)
        def qr():
            q,b=np.linalg.qr(r.normal(size=(n,n)))
            return q*np.sign(np.diag(b))
        u=qr();v=u if k else qr();d=np.geomspace(1,.01,n)
        return (u*d)@v.T,(v/d)@u.T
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
    if backend()=='cpu':
        return solve(a.toarray(),np.eye(a.shape[0]) if k==2 else b,assume_a='pos'),[]
    A=t.tensor(a.toarray(),dtype=t.float64,device='cuda')
    L=t.linalg.cholesky(A)
    G=t.cholesky_inverse(L)
    if k==3:G=G@t.as_tensor(b,device='cuda')
    return G.cpu().numpy(),[]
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
