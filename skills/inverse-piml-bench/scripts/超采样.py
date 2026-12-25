"""郭等，PIML-OFEM，式（10）至（15）。目标块处于材料域内部，四边均有外扩层。"""
import numpy as np,sys,time
from pathlib import Path
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits
from 算例 import Mesh,S,geom
class Extended:
    def __init__(self,n):
        m,_=geom(n)
        self.n=n;self.m=m
        self.pad=l=round(.6*m);self.M=M=m+2*l
        self.grid=g=Mesh(2*(M-1)**2)
        # node numbering: x first, y second, corner order BL,BR,TR,TL
        p=(g.bi[::2]//2);x=(p%(M+1))/M;y=(p//(M+1))/M
        self.L=np.kron(np.stack([(1-x)*(1-y),x*(1-y),x*y,(1-x)*y],axis=1),np.eye(2))
        r=np.arange(g.nd).reshape(M+1,M+1,2)[l:-l,l:-l].flatten()
        # All target nodes are internal in the oversampling patch.
        self.idx=np.searchsorted(g.ii,r)
        assert np.array_equal(g.ii[self.idx],r)
        self.corners=np.arange(2*(m+1)**2).reshape(m+1,m+1,2)[[0,0,m,m],[0,m,m,0]].flatten()
    def materials(self,i,test):
        # Test centers equal the two other Q4 cases by construction.
        rng=np.random.default_rng([342791,self.n,i,int(test)])
        e=rng.uniform(1,10,size=(self.M,self.M))
        if test:
            rg=np.random.default_rng([721944,self.n,i,2])
            l=self.pad
            e[l:-l,l:-l]=rg.uniform(1,10,size=(self.m,self.m))
        return e.ravel()
    def system(self,e):
        from scipy.sparse import coo_matrix
        g=self.grid
        k=coo_matrix(((e[:,None,None]*g.ke).ravel(),g.ij),shape=(g.nd,g.nd)).tocsr()
        return k[g.ii][:,g.ii].tocsc(),k[g.ii][:,g.bi].tocsr()
    def normalize(self,v):
        t=v[self.corners]
        return np.linalg.solve(t.T,v.T).T
    def evaluate(self,i):
        e=self.materials(i,False)
        a,b=self.system(e)
        z=splu(a,permc_spec='MMD_AT_PLUS_A').solve(-(b@self.L))[self.idx]
        h=self.normalize(z)
        assert np.max(abs(h[self.corners]-np.eye(8)))<1.e-10
        return e,h.ravel()
def build(path,n):
    from concurrent.futures import ThreadPoolExecutor
    start=time.perf_counter()
    j=S.index(n);p=Extended(n)
    N=[17408,8704,2176,1088][j]
    a=np.empty((N,p.M**2),dtype=np.float32);b=np.empty((N,16*(p.m+1)**2),dtype=np.float32)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(e,h) in enumerate(pool.map(p.evaluate,range(N))):
            a[i]=e;b[i]=h
    np.save(path/f'os_{n}_x.npy',a);np.save(path/f'os_{n}_y.npy',b)
    print('prepared OS',n,N,time.perf_counter()-start,flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1])
    with threadpool_limits(limits=1):
        for n in S:
            if not (root/f'os_{n}_y.npy').exists():build(root,n)
