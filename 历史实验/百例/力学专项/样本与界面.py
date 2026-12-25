"""2D plane stress. Supervised, energy, static condensation and port spaces."""
import sys,os,csv,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
from scipy.linalg import qr,eigh
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent
U=P.parent/'统一测试'
sys.path.insert(0,str(U/'core'))
from fem import Grid
def draw(m,i,train):
    n=2*(m-1)**2
    idx=i+1000 if train else i
    e=np.random.default_rng([20261224,3901,n,idx,3]).uniform(1,10,m*m)
    h=int(round(.6*m));p=m+2*h
    ep=np.random.default_rng([92477,n,idx]).uniform(1,10,(p,p))
    ep[h:-h,h:-h]=e.reshape(m,m)
    return e,ep.ravel()
def interface(g):
    # Interior cross section at the closest mesh line left of x=1/2.
    m=g.shape[0]
    return np.where(np.isclose(g.xy[g.ii//2,0],(m//2)/m))[0]
def prep(m,dest,N=512):
    h=int(round(m*.6));p=m+2*h
    g=Grid(m,m);ge=Grid(p,p)
    J=interface(g)
    crop=np.arange(ge.nd).reshape(p+1,p+1,2)[h:-h,h:-h].ravel()
    corner=np.arange(g.nd).reshape(m+1,m+1,2)[[0,0,m,m],[0,m,m,0]].ravel()
    rows=[[] for _ in range(6)]
    cov=np.zeros((len(J),len(J)))
    for i in range(N+100):
        train=i<N
        e,ep=draw(m,i if train else i-N,train)
        a,C,b,f=g.parts(g.assemble(e))
        solver=splu(a,permc_spec='MMD_AT_PLUS_A')
        y=solver.solve(b)
        assert np.linalg.norm(a@y-b)/np.linalg.norm(b)<1.e-10
        kc=f-b.T@y
        if train:
            # Transfer from all boundary displacements to the artificial interface.
            eye=np.eye(len(J))
            import scipy.sparse as sp
            cols=np.zeros((g.n,len(J)));cols[J]=eye
            T=(C.T@solver.solve(cols,trans='T')).T
            cov+=T@T.T
            if i==0:
                assert np.allclose(T,solver.solve(C.toarray())[J],rtol=1e-9,atol=1e-10)
        if i in (0,N):
            tmp=g.full(y)
            assert np.allclose(tmp.T@g.assemble(e)@tmp,kc,atol=1.e-10)
        ae,_,be,_=ge.parts(ge.assemble(ep))
        z=ge.full(splu(ae,permc_spec='MMD_AT_PLUS_A').solve(be))[crop]
        z=np.linalg.solve(z[corner].T,z.T).T
        assert np.max(abs(z[corner]-np.eye(8)))<1.e-8
        for dst,v in zip(rows,(e,ep,y,kc,z,b)):dst.append(v)
    # Rigid traces followed by the dominant orthogonal complement.
    rigid=qr(g.ri[J],mode='economic')[0]
    proj=np.eye(len(J))-rigid@rigid.T
    val,V=eigh(proj@cov@proj)
    r=len(J)//2
    D=np.column_stack([rigid,V[:,::-1][:,:r-3]])
    assert np.allclose(D.T@D,np.eye(r),atol=1.e-8)
    d=U/'界面特征模态与空间富集法'
    d.mkdir(exist_ok=True)
    np.savez(d/f'{g.n}.npz',ids=J,V=D,values=val/N)
    np.savez(dest/f'm{m}.npz',E=np.array(rows[0]),pad=np.array(rows[1]),H=np.array(rows[2]),
             K=np.array(rows[3]),Z=np.array(rows[4]),B=np.array(rows[5]),N=N)
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2,user_api='blas'):
        for m in (5,9,17,33):
            if (dest/f'm{m}.npz').exists():continue
            st=time.perf_counter();prep(m,dest)
            print(m,round(time.perf_counter()-st,2),flush=True)
