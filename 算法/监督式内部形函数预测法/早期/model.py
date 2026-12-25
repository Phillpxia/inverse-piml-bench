"""Predict the interior deviation from multilinear interpolation."""
from torch import nn
class Model(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(g.ne,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,g.n*g.nc))
        self.n=g.n
    def forward(self,e):
        return self.net(e/e.mean(1,True)-1).reshape(len(e),self.n,-1)
