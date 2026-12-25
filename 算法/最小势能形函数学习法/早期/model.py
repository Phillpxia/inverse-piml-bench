"""Material branch, coordinate trunk, label-free potential loss."""
import torch
from torch import nn
class Model(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.nc=g.nc
        self.branch=nn.Sequential(nn.Linear(g.ne,256),nn.SiLU(),nn.Linear(256,64*g.nc))
        self.trunk=nn.Sequential(nn.Linear(2*g.d,128),nn.Tanh(),nn.Linear(128,64))
        x=g.xy[g.ii[::g.d]//g.d]
        points=torch.tensor(x,dtype=torch.float32).repeat_interleave(g.d,0)
        self.register_buffer('coords',torch.cat([2*points-1,torch.eye(g.d).repeat(len(x),1)],1))
    def forward(self,e):
        b=self.branch(e/e.mean(1,True)-1).view(len(e),64,self.nc)
        return (self.trunk(self.coords)@b)/8
def potential(h,a,b):
    return (h*(.5*(a@h)-b)).sum((1,2)).mean()
