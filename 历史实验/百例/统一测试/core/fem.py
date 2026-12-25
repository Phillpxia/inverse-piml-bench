"""Unit-thickness plane stress Q4 / solid Hex8. Node index x-fast, DOF interleaved."""
from common import *
from itertools import product
import scipy.sparse as sp
from scipy.sparse.linalg import splu
def nodes(shape):
    return np.indices(shape[::-1])[::-1].reshape(len(shape),-1).T.copy()
def reference(d):
    xy=np.array([[0,0],[1,0],[1,1],[0,1]])
    if d==2: return xy
    return np.c_[np.tile(xy,(2,1)),np.repeat([0,1],4)]
def basis(x,c):
    return np.prod(np.where(c[None],x[:,None],1-x[:,None]),axis=2)
def rigid(x,affine=False):
    d=x.shape[1]
    r=[np.tile(a,len(x)) for a in np.eye(d)]
    for i in range(d):
        for j in range(d):
            if affine or i<j:
                u=np.zeros_like(x)
                u[:,j]=x[:,i]
                if not affine: u[:,i]=-x[:,j]
                r.append(u.ravel())
    return np.stack(r,1)
def element(h,nu=.3):
    d=len(h)
    c=reference(d)
    mu=1/(2+2*nu)
    lam=nu/((1+nu)*(1-(d-1)*nu))
    m=d*len(c)
    k=np.zeros((m,m))
    for xi in product([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)],repeat=d):
        terms=np.where(c,xi,1-np.array(xi))
        grad=np.prod(terms,axis=1)[:,None]*(2*c-1)/terms/h
        t=np.einsum('ai,jk->ajki',grad,np.eye(d)).reshape(m,d,d)
        e=(t+t.transpose(0,2,1))*.5
        tr=np.trace(e,axis1=1,axis2=2)
        k+=lam*np.outer(tr,tr)+2*mu*(e.reshape(m,-1)@e.reshape(m,-1).T)
    return k*np.prod(h)/2**d
class Grid:
    def __init__(self,*shape,size=None):
        self.shape=np.array(shape)
        self.d=d=len(shape)
        self.ne=int(np.prod(shape))
        c=reference(d)
        self.ke=element((np.ones(d) if size is None else np.array(size))/self.shape)
        stride=np.cumprod([1]+[v+1 for v in shape[:-1]])
        self.xy=x=nodes(self.shape+1)/self.shape
        self.nd=d*len(x)
        ed=(nodes(self.shape)@stride)[:,None]+(c@stride)[None,:]
        self.ed=(d*ed[:,:,None]+np.arange(d)).reshape(self.ne,-1).astype(np.int32)
        bg=np.any((x==0)|(x==1),axis=1)
        self.bi=np.where(np.repeat(bg,d))[0]
        self.ii=np.where(np.repeat(~bg,d))[0]
        self.n=len(self.ii)
        self.nc=len(c)*d
        self.L=np.kron(basis(x[bg],c),np.eye(d))
        self.H0=np.kron(basis(x[~bg],c),np.eye(d))
        self.rc=rigid(c.astype(float))
        self.ri=rigid(x[~bg])
        self.Q=np.eye(self.nc)-self.rc@np.linalg.pinv(self.rc)
        aff=rigid(c.astype(float),True)
        self.Qa=np.eye(self.nc)-aff@np.linalg.pinv(aff)
        assert rel(self.L@self.rc,rigid(x[bg]))<2e-13
    def assemble(self,E):
        ed=self.ed
        s=ed.shape[1]
        # COO assembled in strips for Hex8.
        K=sp.csr_matrix((self.nd,self.nd))
        for i in range(0,self.ne,8192):
            q=ed[i:i+8192]
            v=E[i:i+len(q),None,None]*self.ke
            K+=sp.coo_matrix((v.ravel(),(np.repeat(q,s,1).ravel(),np.tile(q,(1,s)).ravel())),shape=K.shape).tocsr()
        return K
    def parts(self,K):
        a=K[self.ii][:,self.ii].tocsc()
        C=-K[self.ii][:,self.bi].tocsr()
        return a,C,C@self.L,self.L.T@(K[self.bi][:,self.bi]@self.L)
    def full(self,H):
        p=np.empty((self.nd,self.nc))
        p[self.bi]=self.L
        p[self.ii]=H
        return p
def stiffness(h,a,b,f):
    t=h.T@b
    return f-t-t.T+h.T@(a@h)
def scores(grid,h,a,b,f,true):
    kc=stiffness(true,a,b,f)
    pred=stiffness(h,a,b,f)
    dh=h-true
    err=dh.T@(a@dh)
    assert norm(pred-kc-err)<1e-9*max(1.,norm(kc),norm(err))
    return dict(eH=rel(h,true),rH=rel(a@h,b),eK=rel(pred,kc),
                eE=np.sqrt(max(0,np.trace(err))/np.sum(true*b)),
                reaction_eK=rel(f-b.T@h,kc),rigid=norm(h@grid.rc-grid.ri),
                identity_abs=norm(pred-kc-err))
def sample(grid,i,split,emin=.01):
    rng=seed(grid.d,grid.ne,104,i,split)
    rho=rng.random(grid.ne)
    if split==3: rho=(rho>.5).astype(float)
    if split==4: rho=np.ones(grid.ne)
    return emin+(1-emin)*rho**3
def direct(shape,allcols=True):
    t=now()
    g=Grid(*shape)
    E=sample(g,0,1)
    a,C,b,f=g.parts(g.assemble(E))
    ta=now()-t
    t=now()
    lu=splu(a,permc_spec='MMD_AT_PLUS_A')
    tf=now()-t
    t=now()
    h=lu.solve(b)
    th=now()-t
    res=rel(a@h,b)
    rigid_err=rel(h@g.rc,g.ri)
    assert res<1e-8 and rigid_err<1e-7 and rel(a@(-h),b)>1.9
    row=dict(shape='x'.join(map(str,shape)),n=g.n,nnz=a.nnz,nnz_LU=lu.nnz,r=g.nc,
             boundary=C.shape[1],assembly_s=ta,factor_s=tf,corner_s=th,rH=res,rigid_error=rigid_err)
    if allcols:
        t=now()
        y=np.zeros_like(h)
        for i in range(0,C.shape[1],16):
            y+=lu.solve(C[:,i:i+16].toarray())@g.L[i:i+16]
        row.update(all_s=now()-t,all_to_corner=rel(y,h))
        assert row['all_to_corner']<1e-9
    print(row)
    return row
if __name__=='__main__':
    rows=[]
    for shape in [(m,m) for m in (3,5,10,20,50,100,200)]+[(201,251)]+[(m,)*3 for m in (3,5,10,17)]:
        rows.append(direct(shape,len(shape)==2 or shape[0]<=5))
        metrics('core','FEM_direct',rows)
