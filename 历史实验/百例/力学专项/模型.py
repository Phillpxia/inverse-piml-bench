"""Q4 mechanical outputs. Dimensions follow the free degrees of freedom of Grid."""
from 样本与界面 import *
import torch as t
from torch import nn
from torch.nn import functional as F
methods=['监督式内部形函数预测法','最小势能形函数学习法','凝聚刚度矩阵直接学习法','超采样编解码网络基函数预测法','力学对称等变网络法','界面特征模态与空间富集法']
def fp(x):return t.as_tensor(x,dtype=t.float32)
class Residual(nn.Module):
    def __init__(self,i,o):
        super().__init__()
        self.f=nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(4,o),nn.GELU(),nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(4,o))
        self.skip=nn.Conv2d(i,o,1)
    def forward(self,x):return F.gelu(self.f(x)+self.skip(x))
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.ModuleList([Residual(1,12),Residual(12,24),Residual(24,36)])
        self.center=Residual(36,48)
        self.up=nn.ModuleList([Residual(84,36),Residual(60,24),Residual(36,12)])
        self.end=nn.Conv2d(12,16,1)
    def forward(self,x):
        skips=[]
        for layer in self.down:
            x=layer(x);skips.append(x);x=F.avg_pool2d(x,2)
        x=self.center(x)
        for layer,y in zip(self.up,skips[::-1]):
            x=layer(t.cat([F.interpolate(x,y.shape[-2:],mode='bilinear',align_corners=False),y],1))
        return self.end(x)
class Model(nn.Module):
    def __init__(self,g,j):
        super().__init__()
        m=int(g.shape[0]);self.m=m;self.j=j;self.n=g.n
        self.register_buffer('H0',fp(g.H0))
        self.register_buffer('Q',fp(g.Q))
        if j==0:
            self.net=nn.Sequential(nn.Linear(g.ne,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,g.n*8))
        if j==1:
            self.branch=nn.Sequential(nn.Linear(g.ne,128),nn.SiLU(),nn.Linear(128,256))
            self.trunk=nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,32))
            coords=2*fp(g.xy[g.ii//2])-1
            self.register_buffer('coord',t.cat((coords,t.eye(2).repeat(g.n//2,1)),1))
        if j==2:
            widths=[50,60,70,80,90,100,90,80,70,60,50]
            layers=[];last=g.ne
            for d,act in zip(widths,'tetetee tete'.replace(' ','')):
                layers.extend([nn.Linear(last,d),nn.Tanh() if act=='t' else nn.ELU()])
                last=d
            assert len(layers)==22
            self.net=nn.Sequential(*layers,nn.Linear(50,64))
            a,_,b,f=g.parts(g.assemble(np.ones(g.ne)))
            self.register_buffer('K0',fp(f-b.T@splu(a).solve(b)))
        if j==3:
            self.net=UNet()
            self.h=round(.6*m);self.p=m+2*self.h
            self.register_buffer('nom',fp(g.full(g.H0)))
            self.register_buffer('corn',t.arange(g.nd).view(m+1,m+1,2)[[0,0,m,m],[0,m,m,0]].flatten())
    def forward(self,e):
        scale=e.mean(1,keepdim=True)
        x=e/scale-1
        if self.j==0:return self.H0+.02*self.net(x).view(len(x),self.n,8)@self.Q
        if self.j==1:
            return self.H0+.025*(self.trunk(self.coord)@self.branch(x).view(-1,32,8))@self.Q
        if self.j==2:
            z=self.net(x).view(-1,8,8)
            return scale[:,:,None]*(self.K0+self.Q@(.05*(z+z.mT))@self.Q)
        z=self.net(x.view(-1,1,self.p,self.p))
        z=F.interpolate(z,(self.p+1,self.p+1),mode='bilinear',align_corners=False)[:,:,self.h:-self.h,self.h:-self.h]
        z=self.nom+.02*z.permute(0,2,3,1).reshape(len(x),-1,8)@self.Q
        return t.linalg.solve(z[:,self.corn].mT,z.mT).mT
def symmaps(g):
    """Signed permutation of displacement components for each symmetry of a square."""
    coord=g.xy[g.ii[::2]//2]
    coarse=np.array([[0,0],[1,0],[1,1],[0,1]])
    m=g.shape[0];cells=(np.indices((m,m))[::-1].reshape(2,-1).T+.5)/m
    out=[]
    def idx(points,Q):
        # forward map old point -> new point
        lookup={tuple(np.rint(2*m*x).astype(int)):j for j,x in enumerate(points)}
        return np.array([lookup[tuple(np.rint(2*m*x).astype(int))] for x in ((points-.5)@Q.T+.5)])
    for a in range(4):
        for flip in [1,-1]:
            Q=np.linalg.matrix_power(np.array([[0,-1],[1,0]]),a)@np.diag([1,flip])
            perm=abs(Q).argmax(0)
            dofs=lambda x:(idx(x,Q)[:,None]*2+perm).ravel()
            out.append([np.argsort(idx(cells,Q)),dofs(coord),dofs(coarse),Q.sum(0)])
    return [t.as_tensor(np.stack(v),device='cuda') for v in zip(*out)]
def equiv(e,net,maps):
    # F_eq(e)=mean_g D_i(g)^T F(g e) D_b(g).
    cell,ii,bb,sign=maps
    y=net(e[cell])
    y=y.gather(1,ii[:,:,None].expand_as(y)).gather(2,bb[:,None,:].expand_as(y))
    return (y*sign.repeat(1,y.size(1)//2)[:,:,None]*sign.repeat(1,4)[:,None,:]).mean(0)
class Element:
    def __init__(self,g):
        self.ed=t.as_tensor(g.ed.astype('int64'),device='cuda')
        self.ii=t.as_tensor(g.ii,device='cuda')
        self.full=fp(g.full(g.H0)).cuda()
        self.ke=fp(g.ke).cuda()
    def gram(self,e,y):
        if y.size(1)!=self.full.size(0):
            h=self.full.expand(len(e),-1,-1).clone()
            h[:,self.ii]=y
        else:h=y
        z=h[:,self.ed]
        return (z.mT@(self.ke@z)*e[:,:,None,None]).sum(1)
def path(j,m):
    d=P/methods[j];d.mkdir(exist_ok=True)
    return d/f'{m}.pt'
def fit(m,j,data):
    t.manual_seed(4320+10*m+j)
    g=Grid(m,m);obj=Element(g)
    net=Model(g,j).cuda()
    N=int(data['N'])
    E=fp(data['E'][:N]).cuda();X=fp(data['pad'][:N]).cuda() if j==3 else E
    Y=None if j==1 else fp(data[['H','H','K','Z'][j]][:N]).cuda()
    epochs=[85,90,130,65][j]
    optim=t.optim.AdamW(net.parameters(),lr=.0002 if j==3 else .002,weight_decay=.00001)
    lr=t.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim,50,T_mult=2,eta_min=1.e-6)
    def loss(idx,validate=False):
        pred=net(X[idx])
        if j==1:
            # Sum over orthogonal corner displacements; no shape label is read.
            return obj.gram(E[idx],pred).diagonal(dim1=-1,dim2=-2).sum(1).mean()
        target=Y[idx]
        if validate:return (pred-target).abs().mean()
        if j==3:
            l=F.smooth_l1_loss(pred,target,beta=.01)
            if epoch>=50:
                kt=obj.gram(E[idx],target)
                kp=obj.gram(E[idx],pred)
                l=l+.1*(t.linalg.matrix_norm(kp-kt)/(t.linalg.matrix_norm(kt)+1.e-8)).mean()
            return l
        return (pred-target).square().mean()
    best=np.inf
    for epoch in range(epochs):
        net.train()
        for ix in t.randperm(N-64,device='cuda').split(64):
            optim.zero_grad(set_to_none=True)
            l=loss(ix)
            l.backward();optim.step()
        lr.step()
        net.eval()
        with t.no_grad():val=float(loss(slice(N-64,N),True))
        if val<best:
            best=val;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};at=epoch+1
    assert np.isfinite(best)
    t.save({'state':state,'epoch':at,'validation':best},path(j,m))
    print(m,j,at,best,flush=True)
if __name__=='__main__':
    t.set_num_threads(4)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    for m in (5,9,17,33):
        with np.load(Path(sys.argv[1])/f'm{m}.npz') as dat:
            for j in (0,1,2,3):
                if not path(j,m).exists():fit(m,j,dat)
