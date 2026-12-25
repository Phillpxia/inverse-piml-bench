"""固定种子、独立训练与测试。二维四节点等参单元的正号耦合块按原全局自由度顺序存储。"""
from pathlib import Path
try:
    import torch as t
except ImportError:
    t=None
import numpy as np
import scipy.sparse as sp
from itertools import product
import sys,time
P=Path(__file__).resolve().parent
F=['随机矩阵','对称正定矩阵','对称正定稀疏矩阵','PIML学习对象','超采样形函数']
S=[32,128,512,2048]
def geom(n):
    m=int((n/2)**.5)+1
    assert 2*(m-1)**2==n
    return m,8*m
def q4(m):
    # Unit square, unit thickness. Engineering shear strain, plane stress.
    nu=.3
    D=np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu**2)
    s=np.array([-1.,1,1,-1]);r=np.array([-1.,-1,1,1])
    ke=np.zeros((8,8))
    for xi,eta in product([-1/np.sqrt(3),1/np.sqrt(3)],repeat=2):
        dx=s*(1+r*eta)*m/2
        dy=r*(1+s*xi)*m/2
        B=np.zeros((3,8));B[0,::2]=B[2,1::2]=dx;B[1,1::2]=B[2,::2]=dy
        ke+=B.T@D@B/(4*m*m)
    return ke
class Mesh:
    def __init__(self,n):
        self.n=n
        m,self.b=geom(n);self.m=m
        nodes=np.arange((m+1)**2).reshape(m+1,m+1)
        cells=nodes[:-1,:-1].flatten()[:,None]+np.array([0,1,m+2,m+1])
        def dof(nodes):return (nodes[...,None]*2+np.array([0,1])).reshape(*nodes.shape[:-1],-1)
        self.ed=dof(cells)
        self.ii=dof(nodes[1:-1,1:-1].flatten())
        self.nd=2*nodes.size
        self.bi=np.setdiff1d(np.arange(self.nd),self.ii)
        self.ke=q4(m)
        i=np.repeat(self.ed,8,1).ravel();j=np.tile(self.ed,(1,8)).ravel()
        self.ij=(i,j)
        row=np.full(self.nd,-1);row[self.ii]=np.arange(n)
        col=row.copy();col[self.bi]=n+np.arange(self.b)
        mask=row[i]>=0
        ii,jj=row[i[mask]],col[j[mask]]
        idx=np.where(jj<n,ii*n+jj,n*n+ii*self.b+jj-n)
        ids,rev=np.unique(idx,return_inverse=True)
        self.ia=ids[ids<n*n];self.ib=ids[ids>=n*n]-n*n
        count=np.bincount(rev);kmax=count.max()
        ix=np.zeros((len(ids),kmax),dtype=np.int32)
        mul=np.zeros((len(ids),kmax))
        order=np.argsort(rev,kind='stable')
        coord=(rev[order],np.arange(len(rev))-np.repeat(count.cumsum()-count,count))
        ix[coord]=(np.flatnonzero(mask)//64)[order]
        mul[coord]=self.ke.ravel()[np.flatnonzero(mask)[order]%64]
        self.map=(ix,mul)
        assert n+len(self.bi)==self.nd and len(self.bi)==self.b
    def assemble(self,e):
        k=sp.coo_matrix(((e[:,None,None]*self.ke).ravel(),self.ij),shape=(self.nd,self.nd)).tocsr()
        return k[self.ii][:,self.ii].tocsc(),k[self.ii][:,self.bi].toarray()
    def device(self):
        self.ix,self.mul=[t.as_tensor(v,device='cuda') for v in self.map]
        self.i1,self.i2=[t.as_tensor(v,device='cuda') for v in (self.ia,self.ib)]
        return self
    def batch(self,e):
        v=(e[:,self.ix]*self.mul).sum(2)
        a=e.new_zeros(len(e),self.n*self.n);b=e.new_zeros(len(e),self.n*self.b)
        a[:,self.i1]=v[:,:len(self.ia)];b[:,self.i2]=v[:,len(self.ia):]
        return v,a.view(-1,self.n,self.n),b.view(-1,self.n,self.b)
def sizes(k,n):
    j=S.index(n)
    samples=([32768,4096,1024,256] if k<2 else [32768,8192,2048,512])[j]
    return samples, max(32,samples//16)
def width(k,n):return ([8192,2048,256,32] if k!=3 else [8192,2048,512,256])[S.index(n)]
def draws(gen,n,num,mesh):
    opt=dict(dtype=t.float64,device='cuda',generator=gen)
    if mesh:
        e=t.rand((num,mesh.m**2),**opt)*9+1
        v,a,b=mesh.batch(e)
        g,info=t.linalg.inv_ex(a)
        assert not info.any()
        return (v,g.flatten(1),t.bmm(g,b).flatten(1))
    def orth():
        q,r=t.linalg.qr(t.randn((num,n,n),**opt))
        return q*r.diagonal(dim1=1,dim2=2).sign().unsqueeze(1)
    u=orth();v=orth()
    d=t.logspace(0,-2,n,dtype=t.float64,device='cuda')
    return tuple(a.flatten(1) for a in [(u*d)@v.mT,(v/d)@u.mT,(u*d)@u.mT,(u/d)@u.mT])
def cachefiles(root,k,n):
    return [root/f'{k}_{n}_{a}.npy' for a in (['x','y','z'] if k else ['x','y','u','v'])]

def prepare(root,k,n):
    paths=cachefiles(root,k,n)
    root.mkdir(parents=True,exist_ok=True)
    mark=paths[-1].with_suffix('.ok')
    if mark.exists():return
    rng=t.Generator(device='cuda').manual_seed(711007+10*n+k)
    mesh=Mesh(n).device() if k else None
    nx,ny=sizes(k,n);count=nx+ny
    num=[512,64,16,4][S.index(n)]
    st=time.perf_counter()
    for i in range(0,count,num):
        data=draws(rng,n,min(num,count-i),mesh)
        if i==0:
            maps=[np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=(count,w.shape[1])) for p,w in zip(paths,data)]
            if mesh:
                e=t.linspace(1,10,mesh.m**2,dtype=t.float64,device='cuda')[None]
                _,a,b=mesh.batch(e)
                a0,b0=mesh.assemble(e[0].cpu().numpy())
                assert np.allclose(a[0].cpu().numpy(),a0.toarray(),atol=1e-13,rtol=1e-13)
                assert np.allclose(b[0].cpu().numpy(),b0,atol=1e-13,rtol=1e-13)
        for f,w in zip(maps,data):f[i:i+num]=w.float().cpu().numpy()
    for f in maps:f.flush()
    mark.touch()
    print('generated',k,n,count,round(time.perf_counter()-st,2),flush=True)
if __name__=='__main__':
    for n in S:
        for k in [0,2]:prepare(Path(sys.argv[1]),k,n)
