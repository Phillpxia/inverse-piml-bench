"""Positive quadratic minus a convex ReLU sum. Shared directions, conditioned gates."""
import torch as t
from torch import nn
from torch.nn.functional import softplus,normalize
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(400,512),nn.SiLU(),nn.Linear(512,401+2*128))
        self.dirs=nn.Parameter(t.randn(128,400))
    def forward(self,a,x):
        xi,r,alpha,b=self.net(a/15).split([400,1,128,128],1)
        w=normalize(self.dirs,dim=1)
        rho=softplus(r)+.1
        for i in range(30):
            h=(x@w.T+b>0).to(x.dtype)
            y=(xi+(h*softplus(alpha))@w)/rho
            if (y-x).norm(dim=1).max().item()<1e-5:break
            x=y
        return y,i+1
    def loss(self,a,target,idx,replay):
        y,_=self(a,t.rand_like(target))
        return (y-target).square().mean()
