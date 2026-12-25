"""Rational coordinate network, discrete nodal forces already assembled."""
import torch as t
from torch import nn
class Rational(nn.Module):
    def __init__(self):
        super().__init__()
        self.c=nn.Parameter(t.tensor([0.,.5,.5,.1,1.]))
    def forward(self,x):
        a,b,c,d,e=self.c
        return (a+x*(b+x*(c+x*d)))/(1+e.abs()*x*x)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,32),Rational(),nn.Linear(32,32),Rational(),nn.Linear(32,1))
    def forward(self,x):
        u,v=t.broadcast_tensors(x[:,None],x[None,:])
        return self.net(t.cat((u,v,(u-v).norm(dim=2,keepdim=True)),2)).squeeze(2)/1000.
