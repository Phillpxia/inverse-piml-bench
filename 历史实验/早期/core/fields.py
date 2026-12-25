"""Conservative S3 diffusion with variable coefficients. Matched independent RHS."""
from learn import *
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from G7_Haar.model import Model as Haar
from X4_FNO.model import Model as FNO
from X6_DeepONet.model import Model as Deep
def system(m,i,split):
    rng=seed(177,m,i,split)
    x,y=np.meshgrid(np.arange(m)/m,np.arange(m)/m)
    u=sum(np.sin(2*np.pi*(x*rng.integers(1,4)+rng.random()))*np.cos(2*np.pi*(y*rng.integers(1,4)+rng.random())) for _ in range(3))
    c=10**(2*(u-u.min())/np.ptp(u)-1)
    if split==2:c=10**rng.choice([-2.,2.],(m,m))
    j=np.arange(m*m).reshape(m,m)
    p=np.r_[j[1:].ravel(),j[:,1:].ravel()]
    q=np.r_[j[:-1].ravel(),j[:,:-1].ravel()]
    v=c.ravel()
    e=2/(1/v[p]+1/v[q])
    d=np.bincount(np.r_[p,q],np.r_[e,e],minlength=m*m)
    d+=v*((j==0)*0+(j%m==0).astype(int)+(j%m==m-1)+(j<m)+(j>=m*m-m)).ravel()
    a=sp.csc_matrix((-np.r_[e,e],(np.r_[p,q],np.r_[q,p])),shape=(m*m,m*m))+sp.diags(d,format='csc')
    return c,a*(m+1)**2+sp.eye(m*m,format='csc')
def trainset(m):
    t=now()
    cs=[];bs=[];xs=[]
    for i in range(1024):
        c,a=system(m,i,0)
        b=seed(13,i).normal(size=(m*m,4))
        cs.append(c);bs.append(b);xs.append(splu(a).solve(b))
    return [tensor(np.stack(v)) for v in (cs,bs,xs)],now()-t
def run(key,cls,data,td):
    torch.manual_seed(11)
    c,b,x=data
    m=16
    t=now()
    model=cls(m)
    def loss(i): return lossrel(model(c[i],b[i]),x[i])
    fit(model,loss,len(c),epochs=32,batch=32,lr=.002)
    off=now()-t+td
    model,_=save_reload(key,'S3',model,seconds=off,m=m)
    rows=[]
    with torch.no_grad():
        for m in ([16,32] if cls==FNO else [16]):
            for split in (1,2):
                for i in range(20):
                    v,a=system(m,i,split)
                    for rhs in ['normal','point','smooth']:
                        rng=seed(448,m,split,i)
                        b0=rng.normal(size=(m*m,8))
                        if rhs=='point':
                            b0=np.zeros_like(b0)
                            b0[rng.integers(0,m*m,8),np.arange(8)]=1
                        if rhs=='smooth':
                            x0,y0=np.meshgrid(np.arange(1,m+1)/(m+1),np.arange(1,m+1)/(m+1))
                            b0=np.stack([(np.sin(np.pi*x0*j)*np.sin(np.pi*y0*k)).ravel() for j in range(1,5) for k in [1,2]],1)
                        for r in [1,8]:
                            b=b0[:,:r].copy()
                            y,ts=bench(lambda:splu(a).solve(b),3)
                            call=lambda b:model(torch.from_numpy(v[None]),torch.from_numpy(b[None]))[0].numpy()
                            z,tm=bench(lambda:call(b),3)
                            rows.append(record(key,'X','S3',m*m,'smooth' if split==1 else 'binary',i,kind=rhs,r=r,
                                    t_offline_s=off,t_total_s=tm,LU_from_A_s=ts,zero=norm(call(0*b)),hom_error=rel(call(2*b),2*z),**xm(z,a@z,b,y)))
    metrics(key,'S3',rows)
if __name__=='__main__':
    data,td=trainset(16)
    for k,m in [('G7_Haar',Haar),('X4_FNO',FNO),('X6_DeepONet',Deep)]:run(k,m,data,td)
