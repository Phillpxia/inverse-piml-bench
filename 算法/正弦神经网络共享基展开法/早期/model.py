"""Joint sine coordinates and matrix/vector basis. Initialize on training POD."""
import torch as t
from torch import nn
class Sine(nn.Module):
    def forward(self,u): return t.sin(u)
class Model(nn.Module):
    def __init__(self,width,d,period=False):
        super().__init__()
        self.period=period
        self.phi=nn.Sequential(nn.Linear(2 if period else 1,64),Sine(),nn.Linear(64,64),Sine(),nn.Linear(64,d))
        self.basis=nn.Parameter(t.empty(d,width))
        self.mu=nn.Parameter(t.zeros(width))
        with t.no_grad(): self.phi[0].weight.uniform_(-12,12)
    def forward(self,p):
        x=p.view(-1,1)
        if self.period: x=t.cat([t.cos(6.283185307179586*x),t.sin(6.283185307179586*x)],1)
        return self.mu+self.phi(x)@self.basis
def fit(y,p,aux=None,steps=1500):
    period=aux is None
    mu=y.mean(0)
    z=y-mu
    e,u=t.linalg.eigh(z@z.T)
    d=min(int((e>e[-1]*1e-6).sum()),24)
    m=Model(y.shape[1],d,period).to(y.device)
    with t.no_grad():
        m.mu.copy_(mu)
        m.basis.copy_(u[:,-d:].T@z/len(p)**.5)
    o=t.optim.Adam([dict(params=m.phi.parameters(),lr=.004),dict(params=[m.mu,m.basis],lr=.0001 if not period else 1.e-5)])
    sch=t.optim.lr_scheduler.CosineAnnealingLR(o,steps)
    for j in range(steps):
        o.zero_grad(set_to_none=True)
        err=((m(p)-y)**2).sum()/z.square().sum()
        if aux is not None:
            q,a=aux
            n=a.size(1)
            pred=m(q).reshape_as(a)
            errors=(a@pred-t.eye(n,device=y.device)).square().sum((1,2))
            # Top-quartile residual resampling, training-domain collocation only.
            err=err+(errors.mean()+errors.topk(len(q)//4).values.mean())/(z.square().sum()/len(p))
        err.backward()
        o.step()
        sch.step()
    return m
