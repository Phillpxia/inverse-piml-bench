"""Coordinate queries by branch/trunk inner products."""
from torch import nn
import torch as t
class Model(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.branch=nn.Sequential(nn.Linear(m*m*2,256),nn.SiLU(),nn.Linear(256,128))
        self.trunk=nn.Sequential(nn.Linear(2,128),nn.Tanh(),nn.Linear(128,128))
        vals=t.arange(1,m+1)/(m+1)
        self.register_buffer('xy',t.cartesian_prod(vals,vals))
    def forward(self,c,b):
        z=t.cat([t.log(c.flatten(1))[:,None].expand_as(b.mT),b.mT],2)
        return self.trunk(self.xy)@self.branch(z).mT/100.
