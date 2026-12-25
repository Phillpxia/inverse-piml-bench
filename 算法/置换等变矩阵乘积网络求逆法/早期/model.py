"""Equivariant over simultaneous row/column permutations. Variable n."""
import torch as t
from torch import nn
class Layer(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.pairs=nn.Linear(d,4,bias=False)
        self.update=nn.Sequential(nn.Linear(4*d+2,d),nn.SiLU(),nn.Linear(d,d))
    def forward(self,x):
        u,v=self.pairs(x).permute(0,3,1,2).chunk(2,1)
        z=(u@v).permute(0,2,3,1)
        return x+self.update(t.cat((x,x.transpose(1,2),x.mean(1,True).expand_as(x),
                                    x.mean(2,True).expand_as(x),z),-1))
class Model(nn.Module):
    def __init__(self,n,d=16):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4,d),*[Layer(d) for _ in range(4)],nn.Linear(d,1))
    def forward(self,a):
        s=a.abs().sum(2).amax(1)[:,None,None]
        u=a/s
        eye=t.eye(a.shape[-1],device=a.device,dtype=a.dtype).expand_as(a)
        x=t.stack((eye,u,u.mT,eye*u),-1)
        return self.net(x).squeeze(-1)/s
